"""Compare classifiers on the frozen feature set, tuning settings without touching the held-out load.

Question answered: "Which model should we use, given these features, judged on loads it has never seen?"

Run from the project root, after the feature set is frozen:
    python experiments/cwru/compare_models.py --features rms kurtosis env_bpfo env_bpfi
Uses development loads only (the lock-box load is never touched here).
Choice rule, fixed in advance: models within one fold-spread of the best mean are tied; the simplest wins.
Output: printed table and docs/feature_engineering/model_comparison.csv; the run is added to experiment_log.csv.
"""

import argparse
import logging
import sys

import pandas as pd

from machineguard.config import DEFAULT_WINDOW_SIZE, DEVELOPMENT_LOADS_HP, FEATURE_ENGINEERING_DIR
from machineguard.data.recording_table import load_window_table
from machineguard.experiment_log import record_experiment
from machineguard.features.registry import FEATURES
from machineguard.features.screening import require_complete
from machineguard.models.candidates import candidate_models
from machineguard.models.comparison import choose_model, compare_models
from machineguard.models.evaluation import DUMMY, evaluate_held_out_load

logger = logging.getLogger(__name__)

OUTPUT_FILE = FEATURE_ENGINEERING_DIR / "model_comparison.csv"


# --- Entry point: the only place that catches errors --------------------------------------------
def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    arguments = parse_arguments(argv)
    try:
        run_comparison(arguments.features, arguments.window_size)
    except (FileNotFoundError, ValueError) as error:
        logger.error("Model comparison stopped: %s", error)
        sys.exit(1)


def parse_arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", nargs="+", required=True, choices=sorted(FEATURES))
    parser.add_argument("--window-size", type=int, default=DEFAULT_WINDOW_SIZE, help="samples per window")
    return parser.parse_args(argv)


# --- The comparison, step by step ----------------------------------------------------------------
def run_comparison(feature_names, window_size):
    window_table = load_development_windows(feature_names, window_size)
    dummy_score = dummy_baseline(window_table, feature_names)
    summaries = compare_models(window_table, feature_names, DEVELOPMENT_LOADS_HP, candidate_models())
    chosen, tied = choose_model(summaries)

    print_report(summaries, dummy_score, chosen, tied)
    save_comparison(summaries, chosen)
    arguments = {"features": feature_names, "window_size": window_size}
    record_experiment("compare_models", arguments, {"chosen": chosen.name, "tied": [item.name for item in tied]})


def load_development_windows(feature_names, window_size):
    window_table = load_window_table(feature_names, window_size)
    window_table = window_table[window_table["load_hp"].isin(DEVELOPMENT_LOADS_HP)]
    require_complete(window_table, feature_names)
    logger.info("%d development windows", len(window_table))
    return window_table


def dummy_baseline(window_table, feature_names):
    """Mean macro-F1 of the do-nothing classifier: the floor every model must clear."""
    scores = [
        evaluate_held_out_load(window_table, feature_names, load)[DUMMY].macro_f1 for load in DEVELOPMENT_LOADS_HP
    ]
    return sum(scores) / len(scores)


def print_report(summaries, dummy_score, chosen, tied):
    print(f"\nMacro-F1 per held-out load {DEVELOPMENT_LOADS_HP}, settings tuned inside the training loads")
    print(f"(dummy classifier: {dummy_score:.2f})")
    for summary in sorted(summaries, key=lambda item: -item.mean_f1):
        per_load = "  ".join(f"{score:.2f}" for score in summary.fold_scores)
        print(
            f"  {summary.name:22s} {per_load}   mean {summary.mean_f1:.2f} +/- {summary.fold_std:.2f}   "
            f"faults called Normal: {summary.faults_called_normal}"
        )
    print(f"\nTied with the best (within one fold-spread): {[item.name for item in tied]}")
    print(f"Chosen by the rule (simplest of the tied): {chosen.name}")
    print("Check the confusion cells and the faults-called-Normal count before accepting; write the reason down.")


def save_comparison(summaries, chosen):
    table = pd.DataFrame(
        {
            "model": [summary.name for summary in summaries],
            "mean_macro_f1": [summary.mean_f1 for summary in summaries],
            "fold_std": [summary.fold_std for summary in summaries],
            "faults_called_normal": [summary.faults_called_normal for summary in summaries],
            "best_parameters_per_load": [str(summary.parameters) for summary in summaries],
            "chosen": [summary.name == chosen.name for summary in summaries],
        }
    )
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUTPUT_FILE, index=False)
    logger.info("Saved %s", OUTPUT_FILE)


if __name__ == "__main__":
    main()
