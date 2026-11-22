import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from machineguard.features.registry import compute_features
from machineguard.prediction import predict_windows, summarise_predictions

WINDOW_SIZE = 256
SAMPLE_RATE_HZ = 12000


def make_signal(amplitude, length=1024, seed=0):
    return amplitude * np.random.default_rng(seed).normal(size=length)


def make_bundle():
    """A tiny model that tells quiet signals (Normal) from loud ones (OR) using peak_to_peak only."""
    rows = []
    for label, amplitude in (("Normal", 0.1), ("OR", 2.0)):
        windows = make_signal(amplitude, length=WINDOW_SIZE * 20).reshape(-1, WINDOW_SIZE)
        features = compute_features(["peak_to_peak"], windows, SAMPLE_RATE_HZ, rpm=1797)
        features["fault_type"] = label
        rows.append(features)
    table = pd.concat(rows, ignore_index=True)
    model = LogisticRegression(max_iter=1000).fit(table[["peak_to_peak"]], table["fault_type"])
    return {"model": model, "features": ["peak_to_peak"], "window_size": WINDOW_SIZE, "sample_rate_hz": SAMPLE_RATE_HZ}


def test_a_loud_signal_is_predicted_as_the_loud_class_in_every_window():
    predicted = predict_windows(make_bundle(), make_signal(2.0, seed=5), rpm=1797)

    assert set(predicted) == {"OR"}


def test_one_prediction_is_made_per_window_using_the_models_window_size():
    predicted = predict_windows(make_bundle(), make_signal(0.1, length=1024), rpm=1797)

    assert len(predicted) == 7  # 50% overlap: starts 0, 128, ... 768


def test_a_signal_shorter_than_one_window_is_refused():
    with pytest.raises(ValueError, match="shorter than one window"):
        predict_windows(make_bundle(), make_signal(1.0, length=100), rpm=1797)


def test_summary_gives_the_majority_label_its_share_and_the_counts():
    result = summarise_predictions(["OR", "OR", "OR", "B"])

    assert result == {"label": "OR", "share": 0.75, "counts": {"OR": 3, "B": 1}}