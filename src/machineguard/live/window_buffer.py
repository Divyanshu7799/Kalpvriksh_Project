"""Turn a stream of sample blocks into the overlapping windows the model was trained on.

This class only buffers and slices. It knows nothing about features, models or alerts, and nothing about where the
samples come from, so it can be tested alone and reused for any sensor.
"""

import numpy as np

from machineguard.config import WINDOW_OVERLAP


class WindowBuffer:
    """Collect blocks with add(); it hands back every window that the new samples completed."""

    def __init__(self, size, overlap=WINDOW_OVERLAP):
        if size <= 1:
            raise ValueError("The window size must be more than one sample.")
        if not 0 <= overlap < 1:
            raise ValueError("The overlap must be in the range [0, 1).")
        self._size = int(size)
        self._hop = int(self._size * (1 - overlap))
        if self._hop <= 0:
            raise ValueError("The overlap leaves no step between windows.")
        self._samples = np.empty(0)

    @property
    def size(self):
        return self._size

    @property
    def hop(self):
        """How many samples the stream advances from one window to the next."""
        return self._hop

    @property
    def pending(self):
        """Samples received but not yet released as part of a finished window."""
        return len(self._samples)

    def add(self, samples, rpm):
        """Add a block recorded at shaft speed `rpm`. Returns the finished windows (possibly none), oldest first.

        A block that is empty, not numbers, or has no valid shaft speed is refused and the buffer stays as it was.
        """
        block = np.asarray(samples, dtype=float).ravel()
        if block.size == 0 or not np.isfinite(block).all():
            raise ValueError("The block of samples is empty or contains values that are not numbers.")
        if rpm is None or not np.isfinite(rpm) or rpm <= 0:
            raise ValueError("The shaft speed must be a positive number.")

        self._samples = np.concatenate([self._samples, block])
        windows = []
        while len(self._samples) >= self._size:
            windows.append(self._samples[: self._size].copy())
            self._samples = self._samples[self._hop :]
        return windows
