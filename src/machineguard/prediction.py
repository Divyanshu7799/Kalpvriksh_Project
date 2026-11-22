"""Use a frozen model on one recording: cut it into windows, compute the model's features, predict."""

from collections import Counter

from machineguard.config import WINDOW_OVERLAP
from machineguard.data.preprocessing import split_into_windows
from machineguard.features.registry import compute_features


def predict_windows(bundle, signal, rpm):
    """One predicted label per window of the signal. The bundle says which features, window size and rate to use."""
    windows = split_into_windows(signal, bundle["window_size"], WINDOW_OVERLAP)
    if len(windows) == 0:
        raise ValueError(f"The signal is shorter than one window ({bundle['window_size']} samples).")
    features = compute_features(bundle["features"], windows, bundle["sample_rate_hz"], rpm)
    return list(bundle["model"].predict(features))


def summarise_predictions(predicted):
    """The majority label, its share of the windows, and how many windows got each label."""
    counts = Counter(predicted)
    label, votes = counts.most_common(1)[0]
    return {"label": label, "share": votes / len(predicted), "counts": dict(counts)}