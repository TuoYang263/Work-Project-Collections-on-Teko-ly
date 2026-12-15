"""R5.5A-1: HTTP client for the NYC V2 dashboard."""

import json
import os

from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen


class ServingError(RuntimeError):
    """Public-safe serving request failure."""

    def __init__(
        self,
        message: str,
        status_code: int | None = None,
    ):
        super().__init__(message)

        self.status_code = status_code


class ServingClient:

    def __init__(self, base_url: str | None = None):

        self.base_url = (
            base_url
            or os.environ.get(
                "NYC_SERVING_API_URL",
                "http://127.0.0.1:8000",
            )
        ).rstrip("/")

    def get_json(
        self,
        endpoint: str,
        *,
        timeout: float = 15.0,
        **parameters,
    ) -> dict:

        url = self.base_url + endpoint

        if parameters:

            url += "?" + urlencode(parameters)

        try:

            with urlopen(
                url,
                timeout=timeout,
            ) as response:

                payload = json.load(response)

        except HTTPError as error:

            messages = {
                409: "Active release changed. Refresh the dashboard.",
                422: "The selected query is not supported.",
                503: "Requested serving data is unavailable.",
            }

            raise ServingError(
                messages.get(
                    error.code,
                    "Serving request failed.",
                ),
                status_code=error.code,
            ) from error

        except (URLError, OSError, ValueError) as error:

            raise ServingError(
                "Unable to retrieve serving data."
            ) from error

        if not isinstance(payload, dict):

            raise ServingError(
                "Invalid serving response."
            )

        return payload

    @staticmethod
    def release_identity(
        response: dict,
    ) -> tuple:

        try:

            if (
                response["schema_version"] != 1
                or response["serving_mode"] != "CACHED"
            ):

                raise ValueError(
                    "Unsupported serving contract"
                )

            return (
                response["schema_version"],
                response["serving_mode"],
                response["gold_release_id"],
                response["activation_id"],
                response["logical_window"],
            )

        except (KeyError, TypeError, ValueError) as error:

            raise ServingError(
                "Invalid release identity."
            ) from error

    def get_pinned(
        self,
        endpoint: str,
        overview: dict,
        *,
        timeout: float = 15.0,
        **parameters,
    ) -> dict:

        expected_identity = self.release_identity(
            overview
        )

        response = self.get_json(
            endpoint,
            timeout=timeout,
            **parameters,
            expected_activation_id=overview["activation_id"],
        )

        if (
            self.release_identity(response)
            != expected_identity
        ):

            raise ServingError(
                "Inconsistent release identity. Refresh the dashboard.",
                status_code=409,
            )

        return response
