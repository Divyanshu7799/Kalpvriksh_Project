import numpy as np
import pytest

from live_helpers import RATE, RPM, make_monitor, quiet
from machineguard.live.replay import run_stream
from machineguard.live.sources import ArrayStreamSource, SignalBlock


class ListSource:
    """A hand-made source: proves run_stream needs only a blocks() method."""

    def __init__(self, blocks):
        self._blocks = blocks

    def blocks(self):
        return iter(self._blocks)


def one_recording(seconds, block_samples=1200):
    return ArrayStreamSource([{"name": "q", "signal": quiet(seconds), "rpm": RPM}], block_samples)


def test_the_stream_is_paced_at_the_requested_speed_and_marked_finished():
    monitor, pauses = make_monitor(), []
    run_stream(monitor, one_recording(2.0), RATE, speed=4.0, sleep=pauses.append)
    assert pauses[0] == pytest.approx(1200 / RATE / 4.0) and monitor.state()["status"]["finished"] is True


def test_a_bad_block_is_skipped_and_the_rest_still_arrive():
    monitor = make_monitor()
    source = ListSource([SignalBlock(np.array([np.nan]), RPM, "x"), SignalBlock(quiet(1.0), RPM, "q")])
    run_stream(monitor, source, RATE, sleep=lambda _: None)
    status = monitor.state()["status"]
    assert status["dropped_blocks"] == 1 and status["readings_total"] > 0


def test_the_stream_can_be_stopped():
    monitor = make_monitor()
    run_stream(monitor, one_recording(3.0), RATE, sleep=lambda _: None, should_stop=lambda: True)
    assert monitor.state()["status"]["waiting"] is True


def test_speed_must_be_positive():
    with pytest.raises(ValueError):
        run_stream(make_monitor(), ListSource([]), RATE, speed=0)
