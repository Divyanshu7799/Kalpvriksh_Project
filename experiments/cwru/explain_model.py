"""Explain the frozen model: what it takes in, what it gives out, and how one window is decided.

Question answered: "What does the model look at, and how does it reach its answer for one window?"

Run from the project root:
    python experiments/cwru/explain_model.py
    python experiments/cwru/explain_model.py --signal data/processed/cwru/OR_237_DE.npy --rpm 1730 --window 0
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from machineguard.config import FINAL_MODEL_FILE, WINDOW_OVERLAP
from machineguard.data.preprocessing import split_into_windows
from machineguard.features.registry import compute_features
from machineguard.models.final_model import load_model_bundle

logger = logging.getLogger(__name__)


# --- Entry point: the only place that catches errors --------------------------------------------
def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    arguments = parse_arguments(argv)
    try:
        explain(arguments.signal, arguments.rpm, arguments.window)
    except (FileNotFoundError, ValueError, IndexError) as error:
        logger.error("Explanation stopped: %s", error)
        sys.exit(1)


def parse_arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--signal", type=Path, help="processed .npy recording, to decide one window of it")
    parser.add_argument("--rpm", type=float, help="shaft speed of that recording (required with --signal)")
    parser.add_argument("--window", type=int, default=0, help="which window of the recording to explain")
    return parser.parse_args(argv)


# --- The explanation, one section per question --------------------------------------------------
def explain(signal_file, rpm, window_number):
    bundle = load_model_bundle(FINAL_MODEL_FILE)
    forest = bundle["model"]
    show_input_and_output(bundle)
    show_forest(forest, bundle["features"])
    if signal_file is not None:
        if rpm is None:
            raise ValueError("--rpm is required together with --signal")
        show_one_window(bundle, signal_file, rpm, window_number)


def show_input_and_output(bundle):
    seconds = bundle["window_size"] / bundle["sample_rate_hz"]
    print("\n=== INPUT: one window of the vibration signal ===")
    print(f"  {bundle['window_size']} samples at {bundle['sample_rate_hz']} Hz = {seconds:.2f} s of vibration")
    print(f"  The model never sees the raw samples. It sees {len(bundle['features'])} numbers computed from them:")
    for name in bundle["features"]:
        print(f"    - {name}")
    print("  (the two env_* features also need the shaft speed in rpm)")
    print("\n=== OUTPUT: one class per window ===")
    print(f"  {list(bundle['model'].classes_)}  (plus a probability for each class)")
    print("  A recording's verdict is the class most of its windows got.")


def show_forest(forest, feature_names):
    print("\n=== THE MODEL: random forest ===")
    print(f"  {len(forest.estimators_)} decision trees, settings tuned on the development loads: {bundle_settings(forest)}")
    print("  Each tree asks yes/no questions such as 'is peak_to_peak above some value?' and ends in a class.")
    print("  The forest averages the trees' class probabilities and returns the highest.")
    print("\n  How much each feature contributed to the trees' splits during training (a description of the model, not proof):")
    importance = pd.Series(forest.feature_importances_, index=feature_names).sort_values(ascending=False)
    for name, value in importance.items():
        print(f"    {name:14s} {value:.2f}")


def bundle_settings(forest):
    return {"max_depth": forest.max_depth, "min_samples_leaf": forest.min_samples_leaf, "max_features": forest.max_features}


def show_one_window(bundle, signal_file, rpm, window_number):
    if not signal_file.is_file():
        raise FileNotFoundError(f"Signal file not found: {signal_file}")
    signal = np.asarray(np.load(signal_file), dtype=float).ravel()
    windows = split_into_windows(signal, bundle["window_size"], WINDOW_OVERLAP)
    if not 0 <= window_number < len(windows):
        raise IndexError(f"Window {window_number} does not exist; the recording has {len(windows)} windows (0-based).")

    features = compute_features(bundle["features"], windows[window_number : window_number + 1], bundle["sample_rate_hz"], rpm)
    forest = bundle["model"]
    probabilities = forest.predict_proba(features)[0]
    votes = pd.Series(forest.classes_[[int(tree.predict(features.to_numpy())[0]) for tree in forest.estimators_]]).value_counts()

    print(f"\n=== ONE WINDOW: window {window_number} of {signal_file.name} at {rpm:g} rpm ===")
    print("  Feature values for this window:")
    for name, value in features.iloc[0].items():
        print(f"    {name:14s} {value:.3f}")
    print(f"  Trees voting for each class: { {name: int(count) for name, count in votes.items()} }")
    print("  Averaged probability per class: " + "  ".join(f"{c} {p:.2f}" for c, p in zip(forest.classes_, probabilities)))
    print(f"  Decision: {forest.classes_[int(np.argmax(probabilities))]}")


if __name__ == "__main__":
    main()