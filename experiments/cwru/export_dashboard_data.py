"""Export the data the MachineGuard Inspector page displays: verdicts, evidence and the normal reference.

Question answered: "What does the frozen model say about these recordings, and what evidence supports it?"

Run from the project root, after train_final_model.py. Recordings are named as in the processed folder, and
their shaft speed is looked up in the labels file, so you never type an rpm that could be wrong:
    python experiments/cwru/export_dashboard_data.py \
        --healthy norml_99_DE --recording norml_99_DE --recording OR_237_DE --out inspector_data.json
Optional: --error-analysis docs/feature_engineering/error_analysis.csv adds the "how small a fault" tab.
Open the Inspector page and load the JSON file.
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

from machineguard.config import CWRU_LABELS_FILE, CWRU_PROCESSED_MANIFEST_FILE, FINAL_MODEL_FILE
from machineguard.dashboard_export import build_export
from machineguard.data.recording_table import load_processed_signal, load_recording_table
from machineguard.models.final_model import load_model_bundle

logger = logging.getLogger(__name__)


# --- Entry point: the only place that catches errors --------------------------------------------
def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    arguments = parse_arguments(argv)
    try:
        export(arguments)
    except (FileNotFoundError, ValueError) as error:
        logger.error("Export stopped: %s", error)
        sys.exit(1)


def parse_arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recording", action="append", required=True, help="recording to play, in order (repeatable)")
    parser.add_argument("--healthy", action="append", required=True, help="healthy recording for the normal range (repeatable)")
    parser.add_argument("--error-analysis", type=Path, help="error_analysis.csv from analyze_errors.py")
    parser.add_argument("--out", type=Path, default=Path("inspector_data.json"))
    return parser.parse_args(argv)


# --- The export, step by step --------------------------------------------------------------------
def export(arguments):
    bundle = load_model_bundle(FINAL_MODEL_FILE)
    table = load_recording_table(CWRU_PROCESSED_MANIFEST_FILE, CWRU_LABELS_FILE)

    recordings = [load_recording(table, name) for name in arguments.recording]
    healthy = [load_recording(table, name) for name in arguments.healthy]
    error_rows = read_error_analysis(arguments.error_analysis)

    data = build_export(bundle, recordings, healthy, error_analysis=error_rows)
    arguments.out.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    logger.info("Wrote %d readings from %d recordings to %s", len(data["readings"]), len(recordings), arguments.out)


def load_recording(table, name):
    matches = table[table["output_file"].map(lambda value: Path(str(value)).stem == name)]
    if matches.empty:
        raise ValueError(f"No processed recording named {name!r}. Names look like OR_237_DE (see the processed folder).")
    row = matches.iloc[0]
    return {
        "name": name,
        "signal": load_processed_signal(row["output_file"]),
        "rpm": float(row["rpm"]),
        "true_label": str(row["fault_type"]),
    }


def read_error_analysis(path):
    if path is None:
        return []
    if not path.is_file():
        raise FileNotFoundError(f"Error analysis file not found: {path}")
    return pd.read_csv(path, dtype=str).to_dict(orient="records")


if __name__ == "__main__":
    main()
