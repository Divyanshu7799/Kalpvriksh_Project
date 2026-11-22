"""Freeze the final model: tune on the development loads, fit once, save.

Question answered: "What exactly is the model we will test once on the lock-box load and then use?"

Run from the project root, once the feature set, window size and model are decided:
    python experiments/cwru/train_final_model.py
Uses development loads (0-2) only. Output: models/final_model.joblib and a line in experiment_log.csv.
The frozen choices live in machineguard/models/final_model.py; changing them means a new, recorded decision.
"""

import logging
import sys

from machineguard.config import DEVELOPMENT_LOADS_HP, FINAL_MODEL_FILE, PROCESSED_SAMPLE_RATE_HZ
from machineguard.data.recording_table import load_window_table
from machineguard.experiment_log import record_experiment
from machineguard.features.screening import require_complete
from machineguard.models.candidates import candidate_by_name
from machineguard.models.final_model import (
    FROZEN_FEATURES,
    FROZEN_MODEL_NAME,
    FROZEN_WINDOW_SIZE,
    save_model_bundle,
    train_final_model,
)

logger = logging.getLogger(__name__)


# --- Entry point: the only place that catches errors --------------------------------------------
def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        freeze_model()
    except (FileNotFoundError, ValueError) as error:
        logger.error("Training stopped: %s", error)
        sys.exit(1)


# --- The freezing, step by step ------------------------------------------------------------------
def freeze_model():
    window_table = load_window_table(FROZEN_FEATURES, FROZEN_WINDOW_SIZE)
    window_table = window_table[window_table["load_hp"].isin(DEVELOPMENT_LOADS_HP)]
    require_complete(window_table, FROZEN_FEATURES)
    logger.info("Training on %d development windows (loads %s)", len(window_table), DEVELOPMENT_LOADS_HP)

    model, parameters = train_final_model(window_table, FROZEN_FEATURES, candidate_by_name(FROZEN_MODEL_NAME))
    save_model_bundle(FINAL_MODEL_FILE, model, FROZEN_FEATURES, FROZEN_WINDOW_SIZE, PROCESSED_SAMPLE_RATE_HZ, parameters)

    print(f"\nFrozen model: {FROZEN_MODEL_NAME}")
    print(f"Features: {FROZEN_FEATURES} | window size: {FROZEN_WINDOW_SIZE} | trained on loads {DEVELOPMENT_LOADS_HP}")
    print(f"Settings chosen on the development loads: {parameters}")
    print(f"Saved to {FINAL_MODEL_FILE}")
    record_experiment(
        "train_final_model",
        {"features": FROZEN_FEATURES, "window_size": FROZEN_WINDOW_SIZE, "model": FROZEN_MODEL_NAME},
        {"parameters": {name: str(value) for name, value in parameters.items()}},
    )


if __name__ == "__main__":
    main()