"""Small stand-ins shared by the live-monitor tests: a rule-based model and synthetic signals."""

import numpy as np

from machineguard.live.monitor import StreamMonitor, build_baseline

SIZE = 2048
RATE = 12000
RPM = 1797.0


class ThresholdModel:
    """Calls a window 'OR' when its first feature (peak_to_peak) is large, otherwise 'Normal'."""

    classes_ = np.array(["B", "IR", "Normal", "OR"])

    def predict_proba(self, features):
        loud = features.iloc[:, 0].to_numpy() > 3.0
        return np.column_stack(
            [np.zeros(len(loud)), np.zeros(len(loud)), np.where(loud, 0.0, 1.0), np.where(loud, 1.0, 0.0)]
        )


def make_bundle():
    return {
        "model": ThresholdModel(),
        "features": ["peak_to_peak", "env_bpfo", "env_bpfi"],
        "window_size": SIZE,
        "sample_rate_hz": RATE,
    }


def quiet(seconds=3.0, seed=0):
    return np.random.default_rng(seed).normal(0, 0.2, int(seconds * RATE))


def loud(seconds=3.0, seed=1):
    return np.random.default_rng(seed).normal(0, 1.0, int(seconds * RATE))


def make_monitor(**options):
    bundle = make_bundle()
    baseline = build_baseline(bundle, [{"signal": quiet(8.0, seed=5), "rpm": RPM}])
    return StreamMonitor(bundle, baseline, "test machine", **options)
