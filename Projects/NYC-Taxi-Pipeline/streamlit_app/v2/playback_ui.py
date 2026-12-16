"""Session-scoped historical playback integration."""

from datetime import date

import streamlit as st

from geo_data import GeoDataError, load_geo_assets
from playback_data import PlaybackDataError
from playback_runner import (
    PLAYBACK_RUNNER,
    PlaybackBusyError,
    PlaybackTimeoutError,
)
from playback_view import (
    build_playback_figure,
    playback_figure_size,
    MAX_FIGURE_BYTES,
)
from serving_client import ServingClient, ServingError
from zone_view import OFFLINE_TOPOJSON_URL


OVERVIEW_KEY = "mobility_overview"
PLAYBACK_KEY = "mobility_playback"


def clear_playback() -> None:
    st.session_state.pop(PLAYBACK_KEY, None)


def refresh_mobility() -> None:
    st.session_state.pop(OVERVIEW_KEY, None)
    st.session_state.pop("mobility_replay_request", None)
    clear_playback()


def get_mobility_overview(
    client: ServingClient,
) -> dict:
    if OVERVIEW_KEY not in st.session_state:
        overview = client.get_json("/api/v1/overview")
        client.release_identity(overview)
        st.session_state[OVERVIEW_KEY] = overview

    return st.session_state[OVERVIEW_KEY]


def playback_identity(
    overview: dict,
    start: date,
    end_exclusive: date,
    zone_type: str,
) -> tuple:
    return (
        overview["gold_release_id"],
        overview["activation_id"],
        start,
        end_exclusive,
        zone_type,
    )


def invalidate_playback(identity: tuple) -> None:
    prepared = st.session_state.get(PLAYBACK_KEY)

    if prepared is not None:
        if prepared["identity"] != identity:
            clear_playback()


def render_playback(
    client: ServingClient,
    overview: dict,
    zones: dict,
    start: date,
    end_exclusive: date,
    zone_type: str,
    *,
    auto_prepare: bool = False,
) -> bool:

    identity = playback_identity(
        overview, start, end_exclusive, zone_type
    )

    invalidate_playback(identity)

    st.subheader("Historical demand replay")

    st.caption(
        "Explore historical taxi demand in consecutive "
        "seven-day periods. Colors represent trips per day. "
        "The final period may contain fewer than seven days."
    )

    prepared = st.session_state.get(PLAYBACK_KEY)

    if prepared is None:
        if not auto_prepare and not st.button(
            "Prepare replay",
            key="prepare_mobility_replay",
        ):
            st.info(
                "Prepare the selected period to explore "
                "how demand changed over time."
            )
            return False

        try:
            with st.spinner("Preparing historical replay..."):
                dataset = PLAYBACK_RUNNER.prepare(
                    client,
                    overview,
                    zones,
                    start,
                    end_exclusive,
                    zone_type,
                )

                assets = load_geo_assets()

                figure = build_playback_figure(
                    dataset,
                    assets,
                )

                if playback_figure_size(figure) > MAX_FIGURE_BYTES:
                    raise PlaybackDataError(
                        "Playback exceeds the figure size budget."
                    )

                prepared = {
                    "identity": identity,
                    "dataset": dataset,
                    "figure": figure,
                }

                st.session_state[PLAYBACK_KEY] = prepared

        except PlaybackBusyError:
            clear_playback()
            st.warning(
                "Another replay is being prepared. "
                "Please try again shortly."
            )
            return False

        except PlaybackTimeoutError:
            clear_playback()
            st.warning(
                "Replay preparation timed out. "
                "Static analysis remains available."
            )
            return False

        except ServingError as error:
            clear_playback()

            if error.status_code == 409:
                st.warning(
                    "The active release changed. "
                    "Select Refresh data before preparing replay."
                )
            else:
                st.warning(
                    "Replay data is temporarily unavailable."
                )
            return False

        except (
            PlaybackDataError,
            GeoDataError,
            KeyError,
            TypeError,
            ValueError,
        ):
            clear_playback()
            st.warning(
                "Replay could not be prepared safely. "
                "Static analysis remains available."
            )
            return False

    dataset = prepared["dataset"]

    st.caption(
        f"{len(dataset.frames)} periods | "
        f"{dataset.total_trips:,} trips across the full selection | "
        f"{zone_type.title()} demand"
    )

    st.plotly_chart(
        prepared["figure"],
        use_container_width=True,
        theme=None,
        config={
            "displaylogo": False,
            "scrollZoom": True,
            "topojsonURL": OFFLINE_TOPOJSON_URL,
        },
        key="historical_mobility_playback",
    )

    st.caption(
        "Playback runs in your browser. "
        "Use Play, Pause or the time slider."
    )

    return True
