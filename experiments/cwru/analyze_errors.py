"""Show where the chosen model still goes wrong, on loads it has never seen.

Question answered: "Which fault types, sizes and positions are mistaken for something else, and for what?"

Run from the project root (development loads only; the lock-box load is never touched):
    python experiments/cwru/analyze_errors.py --features peak_to_peak env_bpfo env_bpfi --window-size 4096
Settings are tuned inside the training loads, exactly as in compare_models.py. Output: printed report and
docs/feature_engineering/error_analysis.csv.
"""

import argparse
import logging
import sys

import pandas as pd

from machineguard.config import (
    CLASS_ORDER,
    CWRU_LABELS_FILE,
    DEFAULT_WINDOW_SIZE,
    DEVELOPMENT_LOADS_HP,
    FEATURE_ENGINEERING_DIR,
)
from machineguard.data.recording_table import load_window_table
from machineguard.experiment_log import record_experiment
from machineguard.features.registry import FEATURES
from machineguard.features.screening import require_complete
from machineguard.models.candidates import candidate_models
from machineguard.models.comparison import evaluate_tuned
from machineguard.models.error_analysis import errors_by_condition
from machineguard.models.candidates import candidate_by_name


logger = logging.getLogger(__name__)

DEFAULT_MODEL = "random forest"
OUTPUT_FILE = FEATURE_ENGINEERING_DIR / "error_analysis.csv"
WORST_CONDITIONS_SHOWN = 10


# --- Entry point: the only place that catches errors --------------------------------------------
def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    arguments = parse_arguments(argv)
    try:
        run_analysis(arguments.features, arguments.window_size, arguments.model)
    except (FileNotFoundError, ValueError) as error:
        logger.error("Error analysis stopped: %s", error)
        sys.exit(1)


def parse_arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", nargs="+", required=True, choices=sorted(FEATURES))
    parser.add_argument("--model", default=DEFAULT_MODEL, help="candidate model name")
    parser.add_argument("--window-size", type=int, default=DEFAULT_WINDOW_SIZE, help="samples per window")
    return parser.parse_args(argv)


# --- The analysis, step by step ------------------------------------------------------------------
def run_analysis(feature_names, window_size, model_name):
    candidate = candidate_by_name(model_name)
    window_table = add_condition_columns(load_development_windows(feature_names, window_size))

    held_out_tables, predictions = [], []
    for load in DEVELOPMENT_LOADS_HP:
        result = evaluate_tuned(window_table, feature_names, load, candidate)
        held_out_tables.append(window_table[window_table["load_hp"] == load])
        predictions.extend(result.predicted)
    scored = pd.concat(held_out_tables, ignore_index=True)

    conditions = errors_by_condition(scored, predictions)
    print_report(scored, predictions, conditions, model_name)
    save_analysis(conditions)
    wrong = int((scored["fault_type"].to_numpy() != pd.Series(predictions).to_numpy()).sum())
    record_experiment(
        "analyze_errors",
        {"features": feature_names, "window_size": window_size, "model": model_name},
        {"windows": len(scored), "wrong": wrong},
    )


# def find_candidate(model_name):
#     candidates = {candidate.name: candidate for candidate in candidate_models()}
#     if model_name not in candidates:
#         raise ValueError(f"Unknown model {model_name!r}. Choose from {sorted(candidates)}")
#     return candidates[model_name]


def load_development_windows(feature_names, window_size):
    window_table = load_window_table(feature_names, window_size)
    window_table = window_table[window_table["load_hp"].isin(DEVELOPMENT_LOADS_HP)]
    require_complete(window_table, feature_names)
    return window_table


def add_condition_columns(window_table):
    """Attach each recording's fault size and OR position from the labels file (as text, so '-' groups cleanly)."""
    labels = pd.read_csv(CWRU_LABELS_FILE, dtype=str)[["file", "size_in", "or_position"]]
    return window_table.merge(labels, on="file", how="left")


def print_report(scored, predictions, conditions, model_name):
    predicted = pd.Series(predictions, name="predicted")
    matrix = pd.crosstab(scored["fault_type"], predicted).reindex(index=CLASS_ORDER, columns=CLASS_ORDER, fill_value=0)
    print(f"\n{model_name}: confusion matrix on held-out development loads (rows = true, columns = predicted)")
    print(matrix.to_string())

    recall = {name: matrix.loc[name, name] / matrix.loc[name].sum() for name in CLASS_ORDER if matrix.loc[name].sum()}
    print("\nRecall per class: " + "  ".join(f"{name} {value:.2f}" for name, value in recall.items()))
    missed = int(matrix.loc[CLASS_ORDER[1:], "Normal"].sum())
    print(f"Faults called Normal: {missed}")

    print(f"\nConditions with the highest error rate (top {WORST_CONDITIONS_SHOWN}):")
    print(conditions.head(WORST_CONDITIONS_SHOWN).to_string(index=False, float_format=lambda value: f"{value:.2f}"))


def save_analysis(conditions):
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    conditions.to_csv(OUTPUT_FILE, index=False)
    logger.info("Saved %s", OUTPUT_FILE)


if __name__ == "__main__":
    main()