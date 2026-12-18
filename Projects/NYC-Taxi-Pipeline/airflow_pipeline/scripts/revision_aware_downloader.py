"""Stage a freshly observed TLC source under its content identity."""
from __future__ import annotations

import hashlib
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

import requests

from scripts import config
from scripts.load_nyc_yellow_taxi_data import (
    CHUNK_SIZE_BYTES, _month_lock, _valid_parquet, _sha256_hex, generate_url,
)
from scripts.source_change_detection import VerifiedSource
from scripts.source_discovery import SourceMetadata


class RevisionDownloadError(RuntimeError):
    """The observed source could not be safely staged."""


class SourceChangedError(RevisionDownloadError):
    """Rediscover the source before retrying."""


@dataclass(frozen=True)
class StagedRevision:
    path: Path
    verified_source: VerifiedSource


def download_revision(session: requests.Session, source: SourceMetadata, *,
                      directory: Path | None = None) -> StagedRevision:
    """Always fetch fresh bytes; reuse a content path only after validation."""
    month = source.data_month
    if not re.fullmatch(r'[0-9]{4}-(0[1-9]|1[0-2])', month):
        raise RevisionDownloadError('Invalid source month')
    year, number = map(int, month.split('-'))
    if year < 2009 or source.url != generate_url(year, number):
        raise RevisionDownloadError('Unexpected source URL')
    if (not re.fullmatch(r'"[^"\r\n]+"', source.etag)
            or not source.last_modified.strip()
            or type(source.size_bytes) is not int or source.size_bytes <= 0):
        raise RevisionDownloadError('Invalid source metadata')
    root = Path(config.TMP_PARQUET_PATH if directory is None else directory)
    target = root / 'revisions' / month
    target.mkdir(parents=True, exist_ok=True)
    temporary = None
    with _month_lock(target, month):
        try:
            with session.get(source.url, headers={'If-Match': source.etag,
                             'Accept-Encoding': 'identity'}, stream=True,
                             timeout=(15, 120), allow_redirects=False) as response:
                if response.status_code == 412:
                    raise SourceChangedError('ETag precondition failed; rediscover')
                if response.status_code != 200:
                    raise RevisionDownloadError(f'Unexpected HTTP {response.status_code}')
                if (response.headers.get('ETag') != source.etag
                        or response.headers.get('Last-Modified') != source.last_modified
                        or response.headers.get('Content-Length') != str(source.size_bytes)):
                    raise SourceChangedError('Response metadata differs; rediscover')
                if response.headers.get('Content-Encoding', 'identity').lower() != 'identity' or response.headers.get('Content-Range') is not None:
                    raise RevisionDownloadError('Unexpected response encoding or range')
                digest = hashlib.sha256()
                written = 0
                with tempfile.NamedTemporaryFile(dir=target, prefix='.download-', suffix='.part', delete=False) as stream:
                    temporary = Path(stream.name)
                    for chunk in response.iter_content(chunk_size=CHUNK_SIZE_BYTES):
                        if not chunk:
                            continue
                        written += len(chunk)
                        if written > source.size_bytes:
                            raise RevisionDownloadError('Response exceeds expected size')
                        stream.write(chunk)
                        digest.update(chunk)
                    stream.flush()
                    os.fsync(stream.fileno())
            if written != source.size_bytes:
                raise RevisionDownloadError('Incomplete download')
            if not _valid_parquet(temporary):
                raise RevisionDownloadError('Invalid TLC Parquet')
            identity = digest.hexdigest()
            destination = target / f'{identity}.parquet'
            if destination.exists():
                if (not destination.is_file() or destination.is_symlink()
                        or _sha256_hex(destination) != identity or not _valid_parquet(destination)):
                    raise RevisionDownloadError('Existing content path is corrupt; recovery required')
            else:
                os.replace(temporary, destination)
            return StagedRevision(destination, VerifiedSource(source, identity))
        except (requests.RequestException, OSError) as exc:
            raise RevisionDownloadError('Source staging failed') from exc
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
