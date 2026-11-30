"""Judge a stream of vibration samples as it arrives, one window at a time, with the frozen model.

The monitor holds no analysis of its own: it cuts the stream into the windows the model was trained on, computes
the same features, asks the same model, and applies the same alert rule as the recorded-data scripts.
"""

import threading
import time
from collections import Counter, deque

import numpy as np
import pandas as pd

from machineguard.alerts import LEVEL_NAMES, AlertTracker
from machineguard.config import WINDOW_OVERLAP
from machineguard.dashboard_export import DEFAULT_RULE, normal_range, relative_spectra
from machineguard.data.preprocessing import split_into_windows
from machineguard.features.bearing_frequencies import defect_frequencies_hz
from machineguard.features.registry import compute_features

# The healthy range was recorded at one speed. A speed more than this far from it can also move the healthy range
# (load changes both), so the gauge scale may no longer fit. 3% is a round figure; the model is already
# less accurate at that speed error (see rpm_sensitivity.csv).
RPM_TOLERANCE_PERCENT = 3.0
SMOOTHING_READINGS = 5
MIN_BASELINE_WINDOWS = 20


def build_baseline(bundle, healthy_recordings):
    """The machine's own 'healthy' reference: normal range per feature, normal spectrum and the rpm it was taken at.

    healthy_recordings: list of {"signal", "rpm"} recorded on this machine while it was known to be healthy.
    """
    size, rate = bundle["window_size"], bundle["sample_rate_hz"]
    tables, spectra, rpms = [], [], []
    for recording in healthy_recordings:
        windows = split_into_windows(np.asarray(recording["signal"], dtype=float).ravel(), size, WINDOW_OVERLAP)
        if len(windows) == 0:
            raise ValueError(f"A healthy recording is shorter than one window ({size} samples).")
        tables.append(compute_features(bundle["features"], windows, rate, recording["rpm"]))
        spectra.append(relative_spectra(windows, rate)[1])
        rpms.extend([recording["rpm"]] * len(windows))
    features = _stack_tables(tables)
    return {
        "windows": len(features),
        "normal_range": normal_range(features),
        "spectrum_median": np.round(np.median(np.vstack(spectra), axis=0), 2).tolist(),
        "rpm": float(np.median(rpms)),
    }


def distance_from_healthy(features, normal):
    """How far the worst signal is above its healthy median. 0 = at the median, 1 = at the edge of the healthy band.

    A display scaling, not a measured wear level.
    """
    worst = 0.0
    for name, value in features.items():
        span = max(normal[name]["high"] - normal[name]["median"], 1e-9)
        worst = max(worst, (value - normal[name]["median"]) / span)
    return worst


def rpm_deviation_percent(rpm, baseline_rpm):
    return abs(rpm - baseline_rpm) / baseline_rpm * 100


class StreamMonitor:
    """Feed it blocks of samples with push(); read the current picture with state() from any thread."""

    def __init__(self, bundle, baseline, machine_name, config_issues=(), mode="replay", rule=None, history=600):
        self._bundle = bundle
        self._baseline = baseline
        self._machine = machine_name
        self._issues = [{"level": issue.level, "message": issue.message} for issue in config_issues]
        if baseline["windows"] < MIN_BASELINE_WINDOWS:
            self._issues.append(
                {
                    "level": "warning",
                    "message": f"The healthy baseline has only {baseline['windows']} windows; its range is unreliable.",
                }
            )
        self._mode = mode
        self._rule = rule or DEFAULT_RULE
        self._size = bundle["window_size"]
        self._hop = int(self._size * (1 - WINDOW_OVERLAP))
        self._rate = bundle["sample_rate_hz"]
        self._tracker = AlertTracker(**self._rule)
        self._buffer = np.empty(0)
        self._windows_done = 0
        self._recent = deque(maxlen=SMOOTHING_READINGS)  # (prediction, distance)
        self._readings = deque(maxlen=history)
        self._events = deque(maxlen=50)
        self._latest_spectrum = None
        self._lock = threading.Lock()
        self._last_update = None
        self._finished = False
        self._dropped_blocks = 0
        self._level = None

    def push(self, samples, rpm, source=""):
        """Add a block of samples recorded at shaft speed `rpm`. Returns the readings from windows that completed."""
        samples = np.asarray(samples, dtype=float).ravel()
        if samples.size == 0 or not np.isfinite(samples).all():
            self._count_dropped()
            raise ValueError("The block of samples is empty or contains values that are not numbers.")
        if not rpm or rpm <= 0 or not np.isfinite(rpm):
            self._count_dropped()
            raise ValueError("The shaft speed must be a positive number.")

        new_readings = []
        with self._lock:
            self._buffer = np.concatenate([self._buffer, samples])
            while len(self._buffer) >= self._size:
                new_readings.append(self._judge(self._buffer[: self._size], rpm, source))
                self._buffer = self._buffer[self._hop :]
            if new_readings:
                self._last_update = time.time()
        return new_readings

    def mark_finished(self):
        with self._lock:
            self._finished = True

    @property
    def mode(self):
        return self._mode

    def status(self):
        """Only the current status (small and cheap): what the fleet overview needs for each machine."""
        with self._lock:
            return self._status(self._latest_reading())

    def state(self):
        """Everything the live page shows, as plain Python values ready for json.dumps."""
        with self._lock:
            latest = self._latest_reading()
            return {
                "meta": {
                    "machine": self._machine,
                    "mode": self._mode,
                    "model": type(self._bundle["model"]).__name__,
                    "features": list(self._bundle["features"]),
                    "window_seconds": round(self._size / self._rate, 3),
                    "hop_seconds": round(self._hop / self._rate, 3),
                    "rule": self._rule,
                    "rpm_tolerance_percent": RPM_TOLERANCE_PERCENT,
                },
                "baseline": {k: self._baseline[k] for k in ("windows", "normal_range", "rpm")},
                "frequencies": self._frequencies(),
                "issues": list(self._issues),
                "status": self._status(latest),
                "readings": list(self._readings),
                "events": list(self._events),
                "latest_spectrum": self._latest_spectrum,
                "baseline_spectrum": self._baseline["spectrum_median"],
                "server_time": time.time(),
            }

    def _judge(self, window, rpm, source):
        features = compute_features(self._bundle["features"], window[None, :], self._rate, rpm)
        probabilities = self._bundle["model"].predict_proba(features)[0]
        classes = self._bundle["model"].classes_
        prediction = str(classes[int(np.argmax(probabilities))])
        feature_values = {name: float(features[name].iloc[0]) for name in features.columns}
        distance = distance_from_healthy(feature_values, self._baseline["normal_range"])
        level = self._tracker.update(prediction != "Normal")
        self._recent.append((prediction, distance))

        reading = {
            "t": round((self._windows_done * self._hop + self._size) / self._rate, 3),
            "source": source,
            "prediction": prediction,
            "confidence": round(float(probabilities.max()), 3),
            "features": {name: round(value, 4) for name, value in feature_values.items()},
            "distance": round(distance, 3),
            "rpm": float(rpm),
            "level": level,
        }
        self._windows_done += 1
        self._readings.append(reading)
        if level != self._level:
            self._events.append(
                {"t": reading["t"], "source": source, "from": self._level, "to": level, "prediction": prediction}
            )
            self._level = level
        self._latest_spectrum = np.round(relative_spectra(window[None, :], self._rate)[1][0], 2).tolist()
        return reading

    def _latest_reading(self):
        return self._readings[-1] if self._readings else None

    def _status(self, latest):
        if latest is None:
            return {"waiting": True, "finished": self._finished, "dropped_blocks": self._dropped_blocks}
        flagged = [prediction for prediction, _ in self._recent if prediction != "Normal"]
        part = Counter(flagged).most_common(1)[0][0] if flagged and latest["level"] > 0 else None
        deviation = rpm_deviation_percent(latest["rpm"], self._baseline["rpm"])
        defects = defect_frequencies_hz(latest["rpm"])
        return {
            "waiting": False,
            "finished": self._finished,
            "level": latest["level"],
            "level_name": LEVEL_NAMES[latest["level"]],
            "part": part,
            "flagged_in_view": len(flagged),
            "readings_in_view": len(self._recent),
            "distance": round(float(np.mean([d for _, d in self._recent])), 3),
            "rpm": latest["rpm"],
            "rpm_deviation_percent": round(deviation, 2),
            "rpm_within_tolerance": deviation <= RPM_TOLERANCE_PERCENT,
            "source": latest["source"],
            "t": latest["t"],
            "readings_total": self._windows_done,
            "dropped_blocks": self._dropped_blocks,
            "bpfo_hz": round(defects["BPFO"], 2),
            "bpfi_hz": round(defects["BPFI"], 2),
            "last_update": self._last_update,
        }

    def _frequencies(self):
        bins = len(self._baseline["spectrum_median"])
        return [round(i * self._rate / self._size, 3) for i in range(bins)]

    def _count_dropped(self):
        with self._lock:
            self._dropped_blocks += 1


def _stack_tables(tables):
    return pd.concat(tables, ignore_index=True)
