"""Check how a wrong shaft speed changes the model's verdict, per fault type.

Question answered: "If the rpm we give the model is off by a few percent, do faults get missed or mislabelled?"

Run from the project root, after train_final_model.py:
    python experiments/cwru/rpm_sensitivity.py
This is a DIAGNOSTIC. It uses the load-3 recordings, which the model never trained on, only to measure
sensitivity. No feature, model or setting may be changed because of what it shows.
Output: a printed table and docs/feature_engineering/rpm_sensitivity.csv.
"""

import logging
import sys

from machineguard.config import (
    CWRU_LABELS_FILE,
    CWRU_PROCESSED_MANIFEST_FILE,
    FEATURE_ENGINEERING_DIR,
    FINAL_MODEL_FILE,
    LOCKBOX_LOAD_HP,
)
from machineguard.data.recording_table import load_processed_signal, load_recording_table
from machineguard.experiment_log import record_experiment
from machineguard.models.final_model import load_model_bundle
from machineguard.models.rpm_sensitivity import sensitivity_table, window_shares
from machineguard.prediction import predict_windows

logger = logging.getLogger(__name__)

RPM_ERRORS_PERCENT = [-10, -5, -3, -1, 0, 1, 3, 5, 10]
OUTPUT_FILE = FEATURE_ENGINEERING_DIR / "rpm_sensitivity.csv"


# --- Entry point: the only place that catches errors --------------------------------------------
def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        run_sensitivity()
    except (FileNotFoundError, ValueError) as error:
        logger.error("Sensitivity check stopped: %s", error)
        sys.exit(1)


# --- The check, step by step ---------------------------------------------------------------------
def run_sensitivity():
    bundle = load_model_bundle(FINAL_MODEL_FILE)
    recordings = load_recording_table(CWRU_PROCESSED_MANIFEST_FILE, CWRU_LABELS_FILE)
    recordings = recordings[recordings["load_hp"] == LOCKBOX_LOAD_HP]

    records = []
    for recording in recordings.itertuples():
        signal = load_processed_signal(recording.output_file)
        for percent in RPM_ERRORS_PERCENT:
            predicted = predict_windows(bundle, signal, recording.rpm * (1 + percent / 100))
            correct, normal = window_shares(predicted, recording.fault_type)
            records.append(
                {"fault_type": recording.fault_type, "rpm_error_percent": percent, "correct_share": correct, "normal_share": normal}
            )

    table = sensitivity_table(records)
    print_report(table, recordings)
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUTPUT_FILE, index=False)
    logger.info("Saved %s", OUTPUT_FILE)
    record_experiment(
        "rpm_sensitivity",
        {"rpm_errors_percent": RPM_ERRORS_PERCENT, "load_hp": LOCKBOX_LOAD_HP, "diagnostic": True},
        {"worst_normal_share": round(float(table[table["fault_type"] != "Normal"]["normal_share"].max()), 4)},
    )


def print_report(table, recordings):
    print(f"\nLoad {LOCKBOX_LOAD_HP} recordings ({len(recordings)} files). Rows: fault type; columns: rpm error in percent.")
    for column, title in (("correct_share", "Share of windows given the CORRECT class"), ("normal_share", "Share of windows called NORMAL")):
        print(f"\n{title}")
        print(table.pivot(index="fault_type", columns="rpm_error_percent", values=column).round(2).to_string())
    print("\nDiagnostic only: change nothing in the model because of this table.")


if __name__ == "__main__":
    main()