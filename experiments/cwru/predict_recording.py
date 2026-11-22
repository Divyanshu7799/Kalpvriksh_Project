"""Predict the condition of one processed recording with the frozen model.

Question answered: "What does the frozen model say about this recording, and how sure is it?"

Run from the project root (the signal is a processed .npy file at the model's sample rate):
    python experiments/cwru/predict_recording.py --signal data/processed/cwru/<file>.npy --rpm 1797
The frequency features need the shaft speed, so --rpm is required.
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

from machineguard.config import FINAL_MODEL_FILE
from machineguard.models.final_model import load_model_bundle
from machineguard.prediction import predict_windows, summarise_predictions

logger = logging.getLogger(__name__)


# --- Entry point: the only place that catches errors --------------------------------------------
def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    arguments = parse_arguments(argv)
    try:
        predict(arguments.signal, arguments.rpm)
    except (FileNotFoundError, ValueError) as error:
        logger.error("Prediction stopped: %s", error)
        sys.exit(1)


def parse_arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--signal", type=Path, required=True, help="processed .npy recording")
    parser.add_argument("--rpm", type=float, required=True, help="shaft speed during the recording")
    return parser.parse_args(argv)


# --- The prediction, step by step ----------------------------------------------------------------
def predict(signal_file, rpm):
    if not signal_file.is_file():
        raise FileNotFoundError(f"Signal file not found: {signal_file}")
    bundle = load_model_bundle(FINAL_MODEL_FILE)
    signal = np.asarray(np.load(signal_file), dtype=float).ravel()
    if signal.size == 0 or not np.isfinite(signal).all():
        raise ValueError(f"Empty or non-finite signal: {signal_file}")

    summary = summarise_predictions(predict_windows(bundle, signal, rpm))
    print(f"\nRecording: {signal_file.name} | rpm {rpm:g} | model features {bundle['features']}")
    print(f"Windows per predicted label: {summary['counts']}")
    print(f"Verdict: {summary['label']}  ({summary['share']:.0%} of windows)")


if __name__ == "__main__":
    main()
    