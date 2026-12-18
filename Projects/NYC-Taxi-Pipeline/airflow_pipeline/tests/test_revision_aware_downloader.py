import hashlib
from dataclasses import replace
from unittest.mock import MagicMock

import pytest
import requests

from scripts import revision_aware_downloader as mod
from scripts.source_discovery import SourceMetadata


@pytest.fixture
def setup_download(monkeypatch, tmp_path):
    source = SourceMetadata('2026-10', mod.generate_url(2026, 10), '"abc"', 'Mon, 07 Dec 2026 16:22:08 GMT', 4)
    session = MagicMock()
    response = session.get.return_value.__enter__.return_value
    response.status_code = 200
    response.headers = {'ETag': source.etag, 'Last-Modified': source.last_modified, 'Content-Length': '4'}
    response.iter_content.return_value = [b'ab', b'cd']
    monkeypatch.setattr(mod, '_valid_parquet', lambda path: True)
    return source, session, response, tmp_path


def run(case):
    source, session, _, directory = case
    return mod.download_revision(session, source, directory=directory)


def test_fresh_and_reuse(setup_download):
    case = setup_download
    first = run(case)
    second = run(case)
    assert first == second
    assert first.path.read_bytes() == b'abcd'
    assert first.verified_source.sha256 == hashlib.sha256(b'abcd').hexdigest()
    assert first.verified_source.metadata == case[0]
    assert case[1].get.call_count == 2
    assert case[1].get.call_args.kwargs['headers']['If-Match'] == case[0].etag
    assert not list(case[3].rglob('*.part'))


def test_revision_preserves_old(setup_download):
    first = run(setup_download)
    setup_download[2].iter_content.return_value = [b'efgh']
    second = run(setup_download)
    assert first.path != second.path
    assert first.path.read_bytes() == b'abcd'


@pytest.mark.parametrize('status', [206, 301, 403, 404, 412, 500])
def test_http_failure(setup_download, status):
    setup_download[2].status_code = status
    with pytest.raises(mod.SourceChangedError if status == 412 else mod.RevisionDownloadError):
        run(setup_download)
    assert not list(setup_download[3].rglob('*.parquet'))


@pytest.mark.parametrize('header,value', [('ETag','"other"'), ('Last-Modified','other'), ('Content-Length','5'), ('Content-Encoding','gzip'), ('Content-Range','bytes 0-3/4')])
def test_response_mismatch(setup_download, header, value):
    setup_download[2].headers[header] = value
    with pytest.raises(mod.RevisionDownloadError):
        run(setup_download)
    setup_download[2].iter_content.assert_not_called()


@pytest.mark.parametrize('body', [[b'a'], [b'abcde'], []])
def test_bad_size(setup_download, body):
    setup_download[2].iter_content.return_value = body
    with pytest.raises(mod.RevisionDownloadError):
        run(setup_download)
    assert not list(setup_download[3].rglob('*.part'))


def test_invalid_parquet(setup_download, monkeypatch):
    monkeypatch.setattr(mod, '_valid_parquet', lambda path: False)
    with pytest.raises(mod.RevisionDownloadError):
        run(setup_download)
    assert not list(setup_download[3].rglob('*.part'))


def test_stream_failure_preserves_old(setup_download):
    first = run(setup_download)
    def interrupted():
        yield b'a'
        raise requests.ConnectionError('interrupted')
    setup_download[2].iter_content.return_value = interrupted()
    with pytest.raises(mod.RevisionDownloadError):
        run(setup_download)
    assert first.path.read_bytes() == b'abcd'
    assert not list(setup_download[3].rglob('*.part'))


def test_corrupt_content_path(setup_download):
    first = run(setup_download)
    first.path.write_bytes(b'bad!')
    with pytest.raises(mod.RevisionDownloadError):
        run(setup_download)
    assert first.path.read_bytes() == b'bad!'


@pytest.mark.parametrize('fields', [{'etag':'W/"abc"'}, {'url':'https://example.com'}, {'size_bytes':0}, {'data_month':'2026-13'}])
def test_invalid_source(setup_download, fields):
    source, session, _, directory = setup_download
    with pytest.raises(mod.RevisionDownloadError):
        mod.download_revision(session, replace(source, **fields), directory=directory)
    session.get.assert_not_called()
