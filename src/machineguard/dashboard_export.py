"""Prepare everything the MachineGuard Inspector page needs to show, from recordings and the frozen model.

The page contains no model and no analysis. It only displays what is computed here, so every number on
screen comes from the same code that was tested and evaluated.
"""

import datetime

import numpy as np

from machineguard.alerts import alert_levels
from machineguard.config import WINDOW_OVERLAP
from machineguard.data.preprocessing import split_into_windows
from machineguard.features.bearing_frequencies import defect_frequencies_hz
from machineguard.features.frequency_domain import BACKGROUND_BAND_HZ, RESONANCE_BAND_HZ, envelope_spectra
from machineguard.features.registry import compute_features

SPECTRUM_MAX_HZ = 400  # the envelope spectrum is shown up to here: it covers the defect frequencies and harmonics
NORMAL_RANGE_PERCENTILES = (1, 50, 99)
DEFAULT_RULE = {"window": 5, "alert_at": 3, "clear_after": 10}


def normal_range(feature_table):
    """Per feature: the low, median and high of healthy windows (1st, 50th and 99th percentile)."""
    result = {}
    for name in feature_table.columns:
        low, median, high = np.nanpercentile(feature_table[name], NORMAL_RANGE_PERCENTILES)
        result[name] = {"low": float(low), "median": float(median), "high": float(high)}
    return result


def relative_spectra(windows, sample_rate_hz):
    """Envelope spectra up to SPECTRUM_MAX_HZ, each divided by its own background level.

    The vertical axis is then 'times the background', the same scale the envelope features use, so a healthy
    bearing sits near 1 whatever the sensor's units.
    """
    frequencies_hz, spectra = envelope_spectra(windows, sample_rate_hz, RESONANCE_BAND_HZ)
    background = (frequencies_hz >= BACKGROUND_BAND_HZ[0]) & (frequencies_hz <= BACKGROUND_BAND_HZ[1])
    level = np.median(spectra[:, background], axis=1, keepdims=True)
    relative = np.divide(spectra, level, out=np.zeros_like(spectra), where=level > 0)
    shown = frequencies_hz <= SPECTRUM_MAX_HZ
    return frequencies_hz[shown], relative[:, shown]


def build_export(bundle, recordings, healthy_recordings, rule=None, error_analysis=None):
    """The data for the page, as plain Python values ready for json.dump.

    recordings / healthy_recordings: lists of {"name", "signal", "rpm", "true_label" (optional)}.
    Healthy recordings define the normal range and the normal spectrum; recordings are played in order.
    """
    rule = rule or DEFAULT_RULE
    model, size, rate = bundle["model"], bundle["window_size"], bundle["sample_rate_hz"]
    feature_names = bundle["features"]
    hop_s = int(size * (1 - WINDOW_OVERLAP)) / rate

    healthy_features, healthy_spectra = [], []
    for recording in healthy_recordings:
        windows = _windows(recording["signal"], size)
        healthy_features.append(compute_features(feature_names, windows, rate, recording["rpm"]))
        healthy_spectra.append(relative_spectra(windows, rate)[1])
    frequencies_hz = relative_spectra(_windows(recordings[0]["signal"], size)[:1], rate)[0]

    readings, spectra, sources, offset_windows = [], [], [], 0
    for recording in recordings:
        windows = _windows(recording["signal"], size)
        features = compute_features(feature_names, windows, rate, recording["rpm"])
        probabilities = model.predict_proba(features)
        predictions = model.classes_[np.argmax(probabilities, axis=1)]
        spectra.extend(np.round(relative_spectra(windows, rate)[1], 2).tolist())
        defects = defect_frequencies_hz(recording["rpm"])
        for index in range(len(windows)):
            readings.append(
                {
                    "t": round((offset_windows + index) * hop_s + size / rate, 3),
                    "source": recording["name"],
                    "prediction": str(predictions[index]),
                    "probabilities": [round(float(value), 3) for value in probabilities[index]],
                    "features": {name: round(float(features[name].iloc[index]), 4) for name in feature_names},
                    "rpm": recording["rpm"],
                    "bpfo_hz": round(defects["BPFO"], 2),
                    "bpfi_hz": round(defects["BPFI"], 2),
                }
            )
        sources.append(
            {
                "name": recording["name"],
                "true_label": recording.get("true_label"),
                "rpm": recording["rpm"],
                "first_reading": offset_windows,
                "readings": len(windows),
            }
        )
        offset_windows += len(windows)

    levels = alert_levels([reading["prediction"] != "Normal" for reading in readings], **rule)
    for reading, level in zip(readings, levels):
        reading["level"] = level

    baseline_features = _concat(healthy_features)
    return {
        "meta": {
            "created": datetime.datetime.now().isoformat(timespec="seconds"),
            "model": type(model).__name__,
            "classes": [str(name) for name in model.classes_],
            "features": list(feature_names),
            "window_size": size,
            "sample_rate_hz": rate,
            "window_seconds": round(size / rate, 3),
            "hop_seconds": round(hop_s, 3),
            "rule": rule,
            "spectrum_max_hz": SPECTRUM_MAX_HZ,
        },
        "baseline": {
            "windows": len(baseline_features),
            "normal_range": normal_range(baseline_features),
            "spectrum_median": np.round(np.median(np.vstack(healthy_spectra), axis=0), 2).tolist(),
        },
        "frequencies_hz": np.round(frequencies_hz, 2).tolist(),
        "sources": sources,
        "readings": readings,
        "spectra": spectra,
        "error_analysis": error_analysis or [],
    }


def _windows(signal, window_size):
    windows = split_into_windows(np.asarray(signal, dtype=float).ravel(), window_size, WINDOW_OVERLAP)
    if len(windows) == 0:
        raise ValueError(f"A recording is shorter than one window ({window_size} samples).")
    return windows


def _concat(tables):
    import pandas as pd

    return pd.concat(tables, ignore_index=True)
