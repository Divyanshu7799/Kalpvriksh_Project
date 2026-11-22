"""Test the frozen model ONCE on the lock-box load, the load that was never used for any decision.

Question answered: "How well does the frozen model work on a load it has never seen, and was never tuned on?"

Run from the project root, only after train_final_model.py, and only when you are ready to accept the result:
    python experiments/cwru/evaluate_final_model.py
The script refuses to run a second time. Report whatever it prints, and change nothing afterwards.
"""

import logging
import sys

from machineguard.config import CLASS_ORDER, FINAL_MODEL_FILE, LOCKBOX_LOAD_HP
from machineguard.data.recording_table import load_window_table
from machineguard.experiment_log import count_lockbox_runs, record_experiment
from machineguard.features.screening import require_complete
from machineguard.models.evaluation import faults_missed_as_normal, recall_per_class
from machineguard.models.final_model import load_model_bundle, require_unused_lockbox, score_on_lockbox

logger = logging.getLogger(__name__)


# --- Entry point: the only place that catches errors --------------------------------------------
def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        evaluate_on_lockbox()
    except (FileNotFoundError, ValueError) as error:
        logger.error("Lock-box evaluation stopped: %s", error)
        sys.exit(1)


# --- The evaluation, step by step ----------------------------------------------------------------
def evaluate_on_lockbox():
    require_unused_lockbox(count_lockbox_runs())  # check first, before touching any data
    bundle = load_model_bundle(FINAL_MODEL_FILE)
    feature_names = bundle["features"]

    window_table = load_window_table(feature_names, bundle["window_size"])
    lockbox_windows = window_table[window_table["load_hp"] == LOCKBOX_LOAD_HP]
    require_complete(lockbox_windows, feature_names)

    macro_f1, confusion, _ = score_on_lockbox(bundle["model"], lockbox_windows, feature_names)
    print_report(bundle, len(lockbox_windows), macro_f1, confusion)

    recalls = recall_per_class(confusion)
    record_experiment(
        "evaluate_final_model",
        {"features": feature_names, "window_size": bundle["window_size"], "final": True},
        {
            "macro_f1": round(float(macro_f1), 4),
            "recall": {name: round(float(value), 4) for name, value in recalls.items()},
            "faults_called_normal": int(faults_missed_as_normal(confusion)),
        },
    )


def print_report(bundle, window_count, macro_f1, confusion):
    print(f"\nFrozen model on the lock-box load ({LOCKBOX_LOAD_HP} HP), {window_count} windows never used before")
    print(f"Features: {bundle['features']} | window size: {bundle['window_size']}")
    print(f"\nMacro-F1: {macro_f1:.2f}   (chance is about 0.25)")
    print(f"\nConfusion matrix (rows = true, columns = predicted). Class order: {CLASS_ORDER}")
    print(confusion)
    recalls = "  ".join(f"{name} {value:.2f}" for name, value in recall_per_class(confusion).items())
    print(f"Recall per class: {recalls}")
    print(f"Faults called Normal: {faults_missed_as_normal(confusion)}")
    print("\nThis load is now used. Report this result as it is; do not change the model and test again.")


if __name__ == "__main__":
    main()