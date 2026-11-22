"""Freeze the chosen model: tune on the development loads, fit once, and save it with what is needed to use it."""

import joblib
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, LeaveOneGroupOut

from machineguard.config import CLASS_ORDER, LOCKBOX_LOAD_HP

FROZEN_FEATURES = ["peak_to_peak", "env_bpfo", "env_bpfi"]
FROZEN_WINDOW_SIZE = 4096
FROZEN_MODEL_NAME = "random forest"


def train_final_model(window_table, feature_names, candidate):
    """Tune the candidate's settings with one inner fold per load, then refit on all of the given windows.

    Only development loads may be given: the lock-box load must stay unseen. Returns (model, best settings).
    """
    if (window_table["load_hp"] == LOCKBOX_LOAD_HP).any():
        raise ValueError(f"The training table contains the lock-box load ({LOCKBOX_LOAD_HP} HP); remove it first.")

    search = GridSearchCV(candidate.estimator, candidate.parameter_grid, cv=LeaveOneGroupOut(), scoring="f1_macro")
    search.fit(window_table[feature_names], window_table["fault_type"], groups=window_table["load_hp"])
    return search.best_estimator_, search.best_params_


def save_model_bundle(path, model, feature_names, window_size, sample_rate_hz, parameters):
    """Save the model together with the facts a user of it must respect: features, window size, sample rate."""
    path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": model,
        "features": list(feature_names),
        "window_size": window_size,
        "sample_rate_hz": sample_rate_hz,
        "parameters": parameters,
    }
    joblib.dump(bundle, path)


def load_model_bundle(path):
    if not path.is_file():
        raise FileNotFoundError(f"No saved model at {path}. Run train_final_model.py first.")
    return joblib.load(path)


def require_unused_lockbox(previous_looks):
    """The lock-box load may be evaluated once. A second look would make it part of the development process."""
    if previous_looks:
        raise ValueError(
            f"The lock-box load was already evaluated {previous_looks} time(s) (see experiment_log.csv). "
            "It cannot be used again as an untouched test."
        )


def score_on_lockbox(model, window_table, feature_names):
    """Macro-F1, confusion matrix and predictions of the frozen model on the lock-box load only."""
    if not (window_table["load_hp"] == LOCKBOX_LOAD_HP).all():
        raise ValueError(f"The lock-box evaluation must use only load {LOCKBOX_LOAD_HP} HP windows.")

    predicted = model.predict(window_table[feature_names])
    true = window_table["fault_type"]
    macro_f1 = f1_score(true, predicted, labels=CLASS_ORDER, average="macro", zero_division=0)
    return macro_f1, confusion_matrix(true, predicted, labels=CLASS_ORDER), predicted