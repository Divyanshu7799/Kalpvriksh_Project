"""Where the samples come from, behind one small interface.

The monitor and the fleet only ever see SignalBlock objects. A real sensor, a data-logger file or a replayed recording
each become a SignalSource; nothing else in the live package changes when the source does.
"""

from dataclasses import dataclass
from typing import Iterator, Protocol

import numpy as np


@dataclass(frozen=True)
class SignalBlock:
    """One packet of vibration samples, the shaft speed it was recorded at, and a label for where it came from."""

    samples: np.ndarray
    rpm: float
    source: str = ""


class SignalSource(Protocol):
    """Anything that can produce blocks in order. blocks() starts again from the beginning on every call."""

    def blocks(self) -> Iterator[SignalBlock]: ...


class ArrayStreamSource:
    """Cut in-memory recordings into equal blocks, one recording after another.

    recordings: list of {"name", "signal", "rpm"}. A final piece shorter than a block is not sent.
    """

    def __init__(self, recordings, block_samples):
        if block_samples <= 0:
            raise ValueError("block_samples must be positive.")
        self._recordings = list(recordings)
        self._block_samples = int(block_samples)

    def blocks(self):
        step = self._block_samples
        for recording in self._recordings:
            signal = recording["signal"]
            for start in range(0, len(signal) - step + 1, step):
                yield SignalBlock(signal[start : start + step], recording["rpm"], recording["name"])
