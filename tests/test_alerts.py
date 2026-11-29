import pytest

from machineguard.alerts import ALERT, HEALTHY, WATCH, alert_levels


def faults(pattern):
    """'..XX.' -> [False, False, True, True, False]: X is a fault reading, . is a Normal one."""
    return [character == "X" for character in pattern]


def test_a_machine_with_only_normal_readings_stays_healthy():
    assert alert_levels(faults("........")) == [HEALTHY] * 8


def test_one_isolated_fault_only_raises_a_watch_and_never_an_alert():
    levels = alert_levels(faults("..X........"), window=5, alert_at=3)

    assert ALERT not in levels
    assert levels[2:7] == [WATCH] * 5  # watched while the fault is in the last five readings
    assert levels[7] == HEALTHY


def test_an_alert_is_raised_when_enough_of_the_last_readings_are_faults():
    levels = alert_levels(faults("..XX.X"), window=5, alert_at=3)

    assert levels[3] == WATCH
    assert levels[5] == ALERT


def test_an_alert_stays_through_a_short_run_of_normal_readings():
    levels = alert_levels(faults("XXX" + "." * 9), window=5, alert_at=3, clear_after=10)

    assert levels[-1] == ALERT


def test_an_alert_clears_after_enough_normal_readings_in_a_row():
    levels = alert_levels(faults("XXX" + "." * 10), window=5, alert_at=3, clear_after=10)

    assert levels[-1] == HEALTHY


def test_a_fault_during_the_clearing_period_restarts_the_count():
    levels = alert_levels(faults("XXX" + "." * 9 + "X" + "." * 9), window=5, alert_at=3, clear_after=10)

    assert levels[-1] == ALERT


@pytest.mark.parametrize("window, alert_at, clear_after", [(5, 0, 10), (5, 6, 10), (5, 3, 4)])
def test_impossible_settings_are_refused(window, alert_at, clear_after):
    with pytest.raises(ValueError):
        alert_levels(faults("X"), window, alert_at, clear_after)


def test_tracker_gives_the_same_levels_as_the_batch_function():
    from machineguard.alerts import AlertTracker

    faults = [False, True, False, True, True, True, False] + [False] * 12
    tracker = AlertTracker()
    assert [tracker.update(fault) for fault in faults] == alert_levels(faults)


def test_tracker_reports_how_many_faults_are_in_view():
    from machineguard.alerts import AlertTracker

    tracker = AlertTracker(window=3, alert_at=2, clear_after=3)
    for fault in [True, False, True, False]:
        tracker.update(fault)
    assert tracker.faults_in_view == 1
