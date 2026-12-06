"""The CWRU adapter: the only code that knows how the processed CWRU recordings are stored and labelled.

It reads processed_manifest.csv and labels.csv and turns a recording name into a plain {"name", "signal", "rpm"} dict.
The live monitor and the fleet never import this module; they receive recordings or a SignalSource.
"""

from pathlib import Path

from machineguard.config import CWRU_LABELS_FILE, CWRU_PROCESSED_DIR, CWRU_PROCESSED_MANIFEST_FILE
from machineguard.data.recording_table import load_processed_signal, load_recording_table
from machineguard.live.sources import ArrayStreamSource

NAMES_SHOWN_IN_ERRORS = 10


class CWRUCatalog:
    """Find processed CWRU recordings by name, e.g. 'OR_237_DE'."""

    def __init__(
        self,
        manifest_file=CWRU_PROCESSED_MANIFEST_FILE,
        labels_file=CWRU_LABELS_FILE,
        processed_dir=CWRU_PROCESSED_DIR,
    ):
        self._table = load_recording_table(manifest_file, labels_file)
        self._processed_dir = processed_dir

    def names(self):
        return sorted(Path(str(value)).stem for value in self._table["output_file"])

    def recording(self, name):
        """One recording as {"name", "signal", "rpm"}. Raises ValueError, listing some names that do exist."""
        matches = self._table[self._table["output_file"].map(lambda value: Path(str(value)).stem == name)]
        if matches.empty:
            shown = ", ".join(self.names()[:NAMES_SHOWN_IN_ERRORS])
            raise ValueError(f"No processed recording named {name!r}. Some that exist: {shown} ...")
        row = matches.iloc[0]
        signal = load_processed_signal(row["output_file"], self._processed_dir)
        return {"name": name, "signal": signal, "rpm": float(row["rpm"])}


class CWRUReplaySource:
    """A SignalSource that replays named CWRU recordings in order, as if they came from a sensor."""

    def __init__(self, catalog, names, block_samples):
        self._inner = ArrayStreamSource([catalog.recording(name) for name in names], block_samples)

    def blocks(self):
        return self._inner.blocks()
