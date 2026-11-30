import numpy as np
import pytest

from live_helpers import RPM, SIZE, loud, make_bundle, make_monitor, quiet
from machineguard.alerts import ALERT, HEALTHY
from machineguard.live.machine_config import WARNING, ConfigIssue
from machineguard.live.monitor import build_baseline, distance_from_healthy, rpm_deviation_percent


def test_one_reading_per_hop_once_a_window_has_filled():
    monitor = make_monitor()
    readings = monitor.push(quiet()[:8192], RPM)
    assert len(readings) == (8192 - SIZE) // (SIZE // 2) + 1


def test_a_block_shorter_than_a_window_gives_no_reading_yet():
    monitor = make_monitor()
    assert monitor.push(quiet()[:1000], RPM) == []
    assert len(monitor.push(quiet()[1000:2100], RPM)) == 1


def test_streaming_in_small_blocks_gives_the_same_readings_as_one_big_block():
    signal = quiet(2.0)
    whole = make_monitor().push(signal, RPM)
    streamed_monitor, streamed = make_monitor(), []
    for start in range(0, len(signal), 700):
        streamed += streamed_monitor.push(signal[start : start + 700], RPM)
    assert [r["features"] for r in streamed] == [r["features"] for r in whole]
    assert [r["t"] for r in streamed] == [r["t"] for r in whole]


def test_a_quiet_machine_stays_healthy():
    monitor = make_monitor()
    monitor.push(quiet(), RPM)
    assert monitor.state()["status"]["level"] == HEALTHY


def test_a_loud_machine_raises_an_alert_and_names_the_part():
    monitor = make_monitor()
    monitor.push(quiet(), RPM)
    monitor.push(loud(), RPM)
    status = monitor.state()["status"]
    assert status["level"] == ALERT and status["part"] == "OR"


def test_status_changes_are_recorded_as_events():
    monitor = make_monitor()
    monitor.push(quiet(), RPM)
    monitor.push(loud(), RPM)
    assert [event["to"] for event in monitor.state()["events"]][-1] == ALERT


def test_before_any_data_the_state_says_it_is_waiting():
    assert make_monitor().state()["status"]["waiting"] is True


@pytest.mark.parametrize("samples", [np.array([]), np.array([1.0, np.nan, 2.0])])
def test_a_bad_block_is_refused_and_counted_and_the_stream_survives(samples):
    monitor = make_monitor()
    with pytest.raises(ValueError):
        monitor.push(samples, RPM)
    monitor.push(quiet(), RPM)
    assert monitor.state()["status"]["dropped_blocks"] == 1


@pytest.mark.parametrize("rpm", [0, -5, float("nan"), None])
def test_a_missing_or_impossible_shaft_speed_is_refused(rpm):
    with pytest.raises(ValueError, match="shaft speed"):
        make_monitor().push(quiet(), rpm)


def test_shaft_speed_within_three_percent_of_the_baseline_is_accepted():
    monitor = make_monitor()
    monitor.push(quiet(), RPM * 1.02)
    assert monitor.state()["status"]["rpm_within_tolerance"] is True


def test_shaft_speed_five_percent_off_the_baseline_is_flagged():
    monitor = make_monitor()
    monitor.push(quiet(), RPM * 1.05)
    assert monitor.state()["status"]["rpm_within_tolerance"] is False


def test_history_is_bounded():
    monitor = make_monitor(history=10)
    monitor.push(quiet(5.0), RPM)
    assert len(monitor.state()["readings"]) == 10


def test_config_issues_are_passed_on_to_the_page():
    issue = ConfigIssue(WARNING, "speed is assumed")
    assert {"level": WARNING, "message": "speed is assumed"} in make_monitor(config_issues=[issue]).state()["issues"]


def test_a_tiny_baseline_is_warned_about():
    bundle = make_bundle()
    baseline = build_baseline(bundle, [{"signal": quiet(1.0), "rpm": RPM}])
    from machineguard.live.monitor import StreamMonitor

    issues = StreamMonitor(bundle, baseline, "m").state()["issues"]
    assert any("baseline" in issue["message"] for issue in issues)


def test_a_baseline_recording_shorter_than_a_window_is_refused():
    with pytest.raises(ValueError, match="shorter than one window"):
        build_baseline(make_bundle(), [{"signal": np.zeros(100), "rpm": RPM}])


def test_baseline_remembers_the_speed_it_was_taken_at():
    baseline = build_baseline(make_bundle(), [{"signal": quiet(4.0), "rpm": 1730.0}])
    assert baseline["rpm"] == 1730.0 and baseline["windows"] > 0


NORMAL = {"a": {"median": 2.0, "high": 4.0}}


@pytest.mark.parametrize("value, expected", [(2.0, 0.0), (4.0, 1.0), (6.0, 2.0), (1.0, 0.0)])
def test_distance_from_healthy_is_zero_at_the_median_and_one_at_the_edge(value, expected):
    assert distance_from_healthy({"a": value}, NORMAL) == pytest.approx(expected)


def test_distance_uses_the_worst_signal():
    normal = {"a": {"median": 0.0, "high": 1.0}, "b": {"median": 0.0, "high": 1.0}}
    assert distance_from_healthy({"a": 0.5, "b": 3.0}, normal) == pytest.approx(3.0)


def test_rpm_deviation_is_a_percentage_of_the_baseline():
    assert rpm_deviation_percent(1700, 1800) == pytest.approx(5.5556, abs=1e-3)


def test_status_alone_matches_the_status_inside_the_full_state():
    monitor = make_monitor()
    monitor.push(quiet(), RPM)
    monitor.push(loud(), RPM)
    assert monitor.status() == monitor.state()["status"]


def test_the_monitor_reports_its_mode():
    assert make_monitor(mode="live").mode == "live"
