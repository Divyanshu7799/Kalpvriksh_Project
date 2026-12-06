import numpy as np
import pytest

from machineguard.live.window_buffer import WindowBuffer


def test_no_window_until_enough_samples_have_arrived():
    buffer = WindowBuffer(size=8, overlap=0.5)
    assert buffer.add(np.arange(7.0), rpm=1800) == []
    assert buffer.pending == 7


def test_windows_overlap_by_the_requested_amount():
    windows = WindowBuffer(size=8, overlap=0.5).add(np.arange(12.0), rpm=1800)
    assert [w.tolist() for w in windows] == [list(range(0, 8)), list(range(4, 12))]


def test_leftover_samples_wait_for_the_next_block():
    buffer = WindowBuffer(size=8, overlap=0.5)
    buffer.add(np.arange(10.0), rpm=1800)  # one window; the hop of 4 leaves 6 samples waiting
    assert buffer.pending == 6


def test_small_blocks_give_the_same_windows_as_one_big_block():
    signal = np.arange(50.0)
    whole = WindowBuffer(size=8, overlap=0.5).add(signal, rpm=1800)
    pieces, buffer = [], WindowBuffer(size=8, overlap=0.5)
    for start in range(0, 50, 7):
        pieces += buffer.add(signal[start : start + 7], rpm=1800)
    assert [w.tolist() for w in pieces] == [w.tolist() for w in whole]


def test_a_returned_window_is_a_copy_so_changing_it_cannot_corrupt_the_stream():
    buffer = WindowBuffer(size=8, overlap=0.5)
    first = buffer.add(np.arange(8.0), rpm=1800)[0]
    first[:] = -1
    assert buffer.add(np.arange(8.0, 12.0), rpm=1800)[0].tolist() == [4, 5, 6, 7, 8, 9, 10, 11]


@pytest.mark.parametrize("samples", [np.array([]), np.array([1.0, np.nan]), np.array([1.0, np.inf])])
def test_a_bad_block_is_refused_and_leaves_the_buffer_untouched(samples):
    buffer = WindowBuffer(size=8, overlap=0.5)
    buffer.add(np.arange(3.0), rpm=1800)
    with pytest.raises(ValueError, match="not numbers|empty"):
        buffer.add(samples, rpm=1800)
    assert buffer.pending == 3


@pytest.mark.parametrize("rpm", [None, 0, -5, float("nan"), float("inf")])
def test_a_missing_or_impossible_shaft_speed_is_refused(rpm):
    buffer = WindowBuffer(size=8, overlap=0.5)
    with pytest.raises(ValueError, match="shaft speed"):
        buffer.add(np.arange(8.0), rpm=rpm)
    assert buffer.pending == 0


@pytest.mark.parametrize("size, overlap", [(0, 0.5), (-4, 0.5), (8, 1.0), (8, -0.1), (1, 0.5)])
def test_impossible_window_settings_are_refused_when_built(size, overlap):
    with pytest.raises(ValueError):
        WindowBuffer(size=size, overlap=overlap)
