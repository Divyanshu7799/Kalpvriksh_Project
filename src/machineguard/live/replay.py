"""Drive a monitor from any SignalSource at a chosen speed.

Nothing here depends on where the blocks come from: a replayed recording, a file or a real sensor all work the same.
"""

import logging
import time

logger = logging.getLogger(__name__)


def run_stream(monitor, source, sample_rate_hz, speed=1.0, sleep=time.sleep, should_stop=lambda: False):
    """Push every block of `source` into the monitor, pausing so the stream arrives at `speed` times real time.

    A bad block (empty, not numbers, no speed) is logged and skipped; the stream keeps going.
    """
    if speed <= 0:
        raise ValueError("speed must be positive.")
    for block in source.blocks():
        if should_stop():
            break
        try:
            monitor.push(block.samples, block.rpm, block.source)
        except ValueError as error:
            logger.warning("Skipped a block from %s: %s", block.source, error)
        sleep(len(block.samples) / sample_rate_hz / speed)
    monitor.mark_finished()
