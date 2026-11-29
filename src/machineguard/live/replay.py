"""Replay recorded signals as if they were arriving from a sensor, so the monitor can be shown without a machine.

This is a stand-in for a real feed. Anything that yields blocks of {"name", "samples", "rpm"} can replace it.
"""

import logging
import time

logger = logging.getLogger(__name__)


def replay_blocks(recordings, block_samples):
    """Yield consecutive blocks from each recording in turn. recordings: list of {"name", "signal", "rpm"}."""
    if block_samples <= 0:
        raise ValueError("block_samples must be positive.")
    for recording in recordings:
        signal = recording["signal"]
        for start in range(0, len(signal) - block_samples + 1, block_samples):
            yield {"name": recording["name"], "samples": signal[start : start + block_samples], "rpm": recording["rpm"]}


def run_stream(monitor, blocks, sample_rate_hz, block_samples, speed=1.0, sleep=time.sleep, should_stop=lambda: False):
    """Push every block into the monitor, pausing so the stream arrives at `speed` times real time.

    A bad block (empty, not numbers, no speed) is logged and skipped; the stream keeps going.
    """
    if speed <= 0:
        raise ValueError("speed must be positive.")
    pause = block_samples / sample_rate_hz / speed
    for block in blocks:
        if should_stop():
            break
        try:
            monitor.push(block["samples"], block["rpm"], block["name"])
        except ValueError as error:
            logger.warning("Skipped a block from %s: %s", block["name"], error)
        sleep(pause)
    monitor.mark_finished()
