import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from machineguard.models.candidates import Candidate
from machineguard.models.final_model import (
    load_model_bundle,
    require_unused_lockbox,
    save_model_bundle,
    score_on_lockbox,
    train_final_model,
)

CLASSES = ["Normal", "B", "IR", "OR"]


def make_table(loads=(0, 1, 2), per_class_per_load=30, seed=0):
    rng = np.random.default_rng(seed)
    parts = []
    for load in loads:
        for class_index, fault_type in enumerate(CLASSES):
            parts.append(
                pd.DataFrame(
                    {
                        "a": (class_index // 2) * 4 + rng.normal(scale=0.5, size=per_class_per_load),
                        "b": (class_index % 2) * 4 + rng.normal(scale=0.5, size=per_class_per_load),
                        "fault_type": fault_type,
                        "load_hp": load,
                    }
                )
            )
    return pd.concat(parts, ignore_index=True)


def logistic_candidate():
    return Candidate(
        "logistic",
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        {"logisticregression__C": [0.1, 1]},
        1,
    )


def test_a_training_table_containing_the_lock_box_load_is_refused():
    with pytest.raises(ValueError, match="lock-box"):
        train_final_model(make_table(loads=(0, 1, 2, 3)), ["a", "b"], logistic_candidate())


def test_the_final_model_learns_the_classes_and_reports_its_settings():
    table = make_table()

    model, parameters = train_final_model(table, ["a", "b"], logistic_candidate())

    assert (model.predict(table[["a", "b"]]) == table["fault_type"]).mean() > 0.9
    assert "logisticregression__C" in parameters


def test_a_saved_model_comes_back_with_its_features_window_size_and_sample_rate(tmp_path):
    table = make_table()
    model, parameters = train_final_model(table, ["a", "b"], logistic_candidate())
    path = tmp_path / "models" / "final.joblib"

    save_model_bundle(path, model, ["a", "b"], 4096, 12000, parameters)
    bundle = load_model_bundle(path)

    assert bundle["features"] == ["a", "b"]
    assert (bundle["window_size"], bundle["sample_rate_hz"]) == (4096, 12000)
    np.testing.assert_array_equal(bundle["model"].predict(table[["a", "b"]]), model.predict(table[["a", "b"]]))


def test_loading_a_missing_model_says_how_to_make_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="train_final_model.py"):
        load_model_bundle(tmp_path / "missing.joblib")


def test_a_second_look_at_the_lock_box_is_refused():
    require_unused_lockbox(0)  # the first look is allowed and raises nothing

    with pytest.raises(ValueError, match="already evaluated"):
        require_unused_lockbox(1)


def test_lock_box_scoring_returns_macro_f1_confusion_and_one_prediction_per_window():
    model, _ = train_final_model(make_table(), ["a", "b"], logistic_candidate())
    lockbox = make_table(loads=(3,), seed=1)

    macro_f1, confusion, predicted = score_on_lockbox(model, lockbox, ["a", "b"])

    assert macro_f1 > 0.9
    assert confusion.shape == (4, 4)
    assert len(predicted) == len(lockbox)


def test_lock_box_scoring_refuses_windows_from_other_loads():
    model, _ = train_final_model(make_table(), ["a", "b"], logistic_candidate())

    with pytest.raises(ValueError, match="only load 3"):
        score_on_lockbox(model, make_table(loads=(2, 3)), ["a", "b"])