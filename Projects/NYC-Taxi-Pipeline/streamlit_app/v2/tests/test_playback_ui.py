"""Session lifecycle tests for historical playback."""

from datetime import date
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import playback_ui as ui

from playback_data import PlaybackDataError
from playback_runner import (
    PlaybackBusyError,
    PlaybackTimeoutError,
)
from serving_client import ServingError


START = date(2023, 1, 1)
END = date(2023, 4, 1)


def make_overview(
    release="release-a",
    activation="a" * 64,
):
    return {
        "schema_version": 1,
        "serving_mode": "CACHED",
        "gold_release_id": release,
        "activation_id": activation,
        "logical_window": {
            "start": START.isoformat(),
            "end_exclusive": END.isoformat(),
            "anchor": "PICKUP_DATETIME",
        },
    }


@pytest.fixture
def context():

    overview = make_overview()
    client = MagicMock()
    client.get_json.return_value = overview

    zones = {"data": {"rows": []}}

    dataset = SimpleNamespace(
        frames=tuple(range(13)),
        total_trips=100,
    )

    figure = MagicMock()

    with (
        patch.object(ui, "st") as streamlit,
        patch.object(ui, "PLAYBACK_RUNNER") as runner,
        patch.object(ui, "load_geo_assets") as assets,
        patch.object(ui, "build_playback_figure") as builder,
        patch.object(ui, "playback_figure_size") as size,
    ):

        streamlit.session_state = {}
        streamlit.button.return_value = False

        runner.prepare.return_value = dataset
        builder.return_value = figure
        size.return_value = 1024

        yield SimpleNamespace(
            st=streamlit,
            state=streamlit.session_state,
            client=client,
            overview=overview,
            zones=zones,
            dataset=dataset,
            figure=figure,
            runner=runner,
            assets=assets,
            builder=builder,
            size=size,
        )


def render(
    context,
    *,
    overview=None,
    start=START,
    end=END,
    zone_type="pickup",
):
    ui.render_playback(
        context.client,
        overview or context.overview,
        context.zones,
        start,
        end,
        zone_type,
    )


def prepare(context):

    context.st.button.return_value = True
    render(context)

    context.st.button.return_value = False

    assert ui.PLAYBACK_KEY in context.state


def test_overview_reused_across_reruns(context):

    first = ui.get_mobility_overview(context.client)
    second = ui.get_mobility_overview(context.client)

    assert first is second

    context.client.get_json.assert_called_once_with(
        "/api/v1/overview"
    )

    context.client.release_identity.assert_called_once_with(
        first
    )


def test_invalid_overview_not_cached(context):

    context.client.release_identity.side_effect = (
        ServingError("Invalid identity")
    )

    with pytest.raises(ServingError):
        ui.get_mobility_overview(context.client)

    assert ui.OVERVIEW_KEY not in context.state


def test_no_automatic_preparation(context):

    render(context)

    context.runner.prepare.assert_not_called()
    context.builder.assert_not_called()
    context.st.plotly_chart.assert_not_called()

    assert ui.PLAYBACK_KEY not in context.state


def test_successful_preparation(context):

    prepare(context)

    context.runner.prepare.assert_called_once_with(
        context.client,
        context.overview,
        context.zones,
        START,
        END,
        "pickup",
    )

    prepared = context.state[ui.PLAYBACK_KEY]

    assert prepared["dataset"] is context.dataset
    assert prepared["figure"] is context.figure

    assert prepared["identity"] == (
        "release-a",
        "a" * 64,
        START,
        END,
        "pickup",
    )

    context.st.plotly_chart.assert_called_once()


def test_repeated_render_reuses_preparation(context):

    prepare(context)

    render(context)
    render(context)

    assert context.runner.prepare.call_count == 1
    assert context.builder.call_count == 1
    assert context.st.plotly_chart.call_count == 3


@pytest.mark.parametrize(
    "selection",
    [
        {"start": date(2023, 1, 8)},
        {"end": date(2023, 3, 25)},
        {"zone_type": "dropoff"},
        {"overview": make_overview(release="release-b")},
        {"overview": make_overview(activation="b" * 64)},
    ],
)
def test_selection_change_invalidates_playback(
    context,
    selection,
):

    prepare(context)

    context.st.plotly_chart.reset_mock()

    render(context, **selection)

    assert ui.PLAYBACK_KEY not in context.state

    assert context.runner.prepare.call_count == 1
    context.st.plotly_chart.assert_not_called()


def test_refresh_clears_session_and_reloads_overview(context):

    ui.get_mobility_overview(context.client)

    prepare(context)

    context.state["unrelated_state"] = "preserved"

    ui.refresh_mobility()

    assert ui.OVERVIEW_KEY not in context.state
    assert ui.PLAYBACK_KEY not in context.state

    assert context.state["unrelated_state"] == "preserved"

    new_overview = make_overview(
        release="release-b",
        activation="b" * 64,
    )

    context.client.get_json.return_value = new_overview

    assert (
        ui.get_mobility_overview(context.client)
        is new_overview
    )

    assert context.client.get_json.call_count == 2


@pytest.mark.parametrize(
    "error, expected_message",
    [
        (
            PlaybackBusyError("Busy"),
            "Another replay",
        ),
        (
            PlaybackTimeoutError("Timeout"),
            "timed out",
        ),
        (
            ServingError("Changed", status_code=409),
            "Refresh data",
        ),
        (
            ServingError("Unavailable", status_code=503),
            "temporarily unavailable",
        ),
        (
            PlaybackDataError("Reconciliation failed"),
            "could not be prepared safely",
        ),
    ],
)
def test_preparation_failure_does_not_publish(
    context,
    error,
    expected_message,
):

    context.st.button.return_value = True
    context.runner.prepare.side_effect = error

    render(context)

    assert ui.PLAYBACK_KEY not in context.state

    context.builder.assert_not_called()
    context.st.plotly_chart.assert_not_called()

    warning = context.st.warning.call_args.args[0]

    assert expected_message in warning


def test_figure_failure_does_not_publish(context):

    context.st.button.return_value = True

    context.builder.side_effect = ValueError(
        "Invalid figure"
    )

    render(context)

    assert ui.PLAYBACK_KEY not in context.state
    context.st.plotly_chart.assert_not_called()


def test_oversized_figure_does_not_publish(context):

    context.st.button.return_value = True

    context.size.return_value = (
        ui.MAX_FIGURE_BYTES + 1
    )

    render(context)

    assert ui.PLAYBACK_KEY not in context.state
    context.st.plotly_chart.assert_not_called()


def test_figure_at_budget_is_accepted(context):

    context.size.return_value = ui.MAX_FIGURE_BYTES

    prepare(context)

    assert ui.PLAYBACK_KEY in context.state


def test_retry_after_failure(context):

    context.st.button.return_value = True

    context.runner.prepare.side_effect = (
        PlaybackTimeoutError("Timeout")
    )

    render(context)

    assert ui.PLAYBACK_KEY not in context.state

    context.runner.prepare.side_effect = None

    render(context)

    assert ui.PLAYBACK_KEY in context.state
    assert context.runner.prepare.call_count == 2


def test_sessions_do_not_share_prepared_data(context):

    prepare(context)

    first_session = context.state

    context.st.session_state = {}

    render(context)

    assert ui.PLAYBACK_KEY in first_session

    assert (
        ui.PLAYBACK_KEY
        not in context.st.session_state
    )

    assert context.runner.prepare.call_count == 1
