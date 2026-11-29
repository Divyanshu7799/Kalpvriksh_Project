import numpy as np
import pytest

from live_helpers import RATE, RPM, make_monitor, quiet
from machineguard.live.replay import replay_blocks, run_stream


def test_replay_yields_whole_blocks_in_order_and_labels_them():
    recordings = [
        {"name": "a", "signal": np.arange(10.0), "rpm": 1.0},
        {"name": "b", "signal": np.arange(7.0), "rpm": 2.0},
    ]
    blocks = list(replay_blocks(recordings, 4))
    assert [b["name"] for b in blocks] == ["a", "a", "b"] and blocks[1]["samples"].tolist() == [4, 5, 6, 7]


def test_replay_refuses_a_block_size_of_zero():
    with pytest.raises(ValueError):
        list(replay_blocks([], 0))


def test_the_stream_is_paced_at_the_requested_speed_and_marked_finished():
    monitor, pauses = make_monitor(), []
    blocks = replay_blocks([{"name": "q", "signal": quiet(2.0), "rpm": RPM}], 1200)
    run_stream(monitor, blocks, RATE, 1200, speed=4.0, sleep=pauses.append)
    assert pauses[0] == pytest.approx(1200 / RATE / 4.0) and monitor.state()["status"]["finished"] is True


def test_a_bad_block_is_skipped_and_the_rest_still_arrive():
    monitor = make_monitor()
    blocks = iter(
        [{"name": "x", "samples": np.array([np.nan]), "rpm": RPM}, {"name": "q", "samples": quiet(1.0), "rpm": RPM}]
    )
    run_stream(monitor, blocks, RATE, 1200, sleep=lambda _: None)
    status = monitor.state()["status"]
    assert status["dropped_blocks"] == 1 and status["readings_total"] > 0


def test_the_stream_can_be_stopped():
    monitor = make_monitor()
    blocks = replay_blocks([{"name": "q", "signal": quiet(3.0), "rpm": RPM}], 1200)
    run_stream(monitor, blocks, RATE, 1200, sleep=lambda _: None, should_stop=lambda: True)
    assert monitor.state()["status"]["waiting"] is True


def test_speed_must_be_positive():
    with pytest.raises(ValueError):
        run_stream(make_monitor(), iter([]), RATE, 1200, speed=0)
