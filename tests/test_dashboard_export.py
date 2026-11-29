import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from machineguard.dashboard_export import build_export, normal_range, relative_spectra
from machineguard.features.registry import compute_features

WINDOW_SIZE = 1024
SAMPLE_RATE_HZ = 12000
RPM = 1797


def noise(amplitude, length, seed):
    return amplitude * np.random.default_rng(seed).normal(size=length)


def make_bundle():
    """A model that separates quiet (Normal) from loud (OR) signals using peak_to_peak only."""
    rows = []
    for label, amplitude in (("Normal", 0.1), ("OR", 2.0)):
        windows = noise(amplitude, WINDOW_SIZE * 30, seed=1).reshape(-1, WINDOW_SIZE)
        table = compute_features(["peak_to_peak"], windows, SAMPLE_RATE_HZ, RPM)
        table["fault_type"] = label
        rows.append(table)
    table = pd.concat(rows, ignore_index=True)
    model = LogisticRegression(max_iter=1000).fit(table[["peak_to_peak"]], table["fault_type"])
    return {"model": model, "features": ["peak_to_peak"], "window_size": WINDOW_SIZE, "sample_rate_hz": SAMPLE_RATE_HZ}


def recording(name, amplitude, seed, label):
    return {"name": name, "signal": noise(amplitude, WINDOW_SIZE * 8, seed), "rpm": RPM, "true_label": label}


def test_the_normal_range_runs_from_the_low_to_the_high_end_of_healthy_windows():
    table = pd.DataFrame({"x": np.arange(101.0)})

    result = normal_range(table)["x"]

    assert result == {"low": 1.0, "median": 50.0, "high": 99.0}


def test_relative_spectra_are_scaled_by_their_own_background_so_units_do_not_matter():
    windows = noise(1.0, WINDOW_SIZE * 4, seed=3).reshape(-1, WINDOW_SIZE)

    _, small = relative_spectra(windows, SAMPLE_RATE_HZ)
    _, large = relative_spectra(windows * 50, SAMPLE_RATE_HZ)

    np.testing.assert_allclose(small, large, rtol=1e-6)


def test_the_export_has_one_reading_one_spectrum_and_one_level_per_window():
    export = build_export(
        make_bundle(),
        [recording("quiet", 0.1, 5, "Normal"), recording("loud", 2.0, 6, "OR")],
        [recording("healthy", 0.1, 7, "Normal")],
    )

    assert len(export["readings"]) == len(export["spectra"]) == 2 * 15  # 8 windows of data at 50% overlap -> 15
    assert all("level" in reading for reading in export["readings"])
    assert len(export["spectra"][0]) == len(export["frequencies_hz"]) == len(export["baseline"]["spectrum_median"])


def test_a_quiet_recording_is_predicted_normal_and_a_loud_one_raises_an_alert():
    export = build_export(
        make_bundle(),
        [recording("quiet", 0.1, 5, "Normal"), recording("loud", 2.0, 6, "OR")],
        [recording("healthy", 0.1, 7, "Normal")],
    )
    quiet = [r for r in export["readings"] if r["source"] == "quiet"]
    loud = [r for r in export["readings"] if r["source"] == "loud"]

    assert {r["prediction"] for r in quiet} == {"Normal"}
    assert {r["prediction"] for r in loud} == {"OR"}
    assert max(r["level"] for r in quiet) == 0
    assert loud[-1]["level"] == 2


def test_readings_follow_each_other_in_time():
    export = build_export(make_bundle(), [recording("a", 0.1, 1, "Normal"), recording("b", 2.0, 2, "OR")], [recording("h", 0.1, 3, "Normal")])

    times = [reading["t"] for reading in export["readings"]]

    assert times == sorted(times)
    assert times[1] - times[0] == pytest.approx(export["meta"]["hop_seconds"])


def test_a_recording_shorter_than_one_window_is_refused():
    short = {"name": "short", "signal": noise(1.0, 100, 1), "rpm": RPM}

    with pytest.raises(ValueError, match="shorter than one window"):
        build_export(make_bundle(), [short], [recording("h", 0.1, 3, "Normal")])
