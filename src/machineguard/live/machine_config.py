"""What is specific to one machine, kept in a file instead of in the code, and a check that refuses a bad match.

The frozen model was trained on one bearing (CWRU drive end) at one sampling rate, with one resonance band.
Pointing it at a different machine silently gives wrong answers, so the monitor checks the machine's
configuration against what the model was trained on, and refuses to start if they do not match.
"""

import json
from dataclasses import dataclass
from math import cos, radians

from machineguard.features.bearing_frequencies import DEFECT_MULTIPLIERS
from machineguard.features.frequency_domain import RESONANCE_BAND_HZ

MULTIPLIER_TOLERANCE = 0.01  # a defect frequency off by more than 1% lands in a different frequency bin
ERROR, WARNING = "error", "warning"


@dataclass(frozen=True)
class BearingGeometry:
    balls: int
    ball_diameter: float  # any length unit, but the same unit as pitch_diameter
    pitch_diameter: float
    contact_angle_deg: float = 0.0

    def __post_init__(self):
        if self.balls < 3:
            raise ValueError("A bearing needs at least 3 rolling elements.")
        if not 0 < self.ball_diameter < self.pitch_diameter:
            raise ValueError("Need 0 < ball_diameter < pitch_diameter.")


@dataclass(frozen=True)
class MachineConfig:
    name: str
    geometry: BearingGeometry
    sample_rate_hz: int
    resonance_band_hz: tuple
    rpm_source: str  # "measured" (a tachometer value comes with the data) or "fixed" (assumed constant)


@dataclass(frozen=True)
class ConfigIssue:
    level: str  # ERROR stops the monitor; WARNING is shown on screen
    message: str


CWRU_DRIVE_END = BearingGeometry(balls=9, ball_diameter=0.3126, pitch_diameter=1.537, contact_angle_deg=0.0)


def defect_multipliers(geometry):
    """Defect frequencies as multiples of the shaft rotation frequency, from the bearing geometry."""
    ratio = geometry.ball_diameter / geometry.pitch_diameter * cos(radians(geometry.contact_angle_deg))
    half_balls = geometry.balls / 2
    return {
        "BPFO": half_balls * (1 - ratio),
        "BPFI": half_balls * (1 + ratio),
        "2xBSF": 2 * (geometry.pitch_diameter / (2 * geometry.ball_diameter)) * (1 - ratio**2),
        "FTF": 0.5 * (1 - ratio),
    }


def load_machine_config(path):
    """Read a machine configuration file (JSON). Raises ValueError that names what is missing or wrong."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        geometry = BearingGeometry(**raw["geometry"])
        low, high = raw["resonance_band_hz"]
        return MachineConfig(
            name=str(raw["name"]),
            geometry=geometry,
            sample_rate_hz=int(raw["sample_rate_hz"]),
            resonance_band_hz=(float(low), float(high)),
            rpm_source=str(raw["rpm_source"]),
        )
    except json.JSONDecodeError as error:
        raise ValueError(f"{path} is not valid JSON: {error}") from error
    except (KeyError, TypeError) as error:
        raise ValueError(f"{path} is missing or has a wrong field: {error}") from error


def check_config(config, bundle):
    """Compare a machine with what the frozen model was trained on. Returns a list of ConfigIssue."""
    issues = []
    if config.sample_rate_hz != bundle["sample_rate_hz"]:
        issues.append(
            ConfigIssue(
                ERROR,
                f"The sensor samples at {config.sample_rate_hz} Hz but the model needs {bundle['sample_rate_hz']} Hz. "
                "Resample the signal before it reaches the monitor.",
            )
        )
    wanted = defect_multipliers(config.geometry)
    for name in ("BPFO", "BPFI"):
        trained = DEFECT_MULTIPLIERS[name]
        if abs(wanted[name] - trained) / trained > MULTIPLIER_TOLERANCE:
            issues.append(
                ConfigIssue(
                    ERROR,
                    f"{name} is {wanted[name]:.3f} x shaft speed for this bearing, but the model was trained with "
                    f"{trained:.3f}. Its features would look at the wrong frequencies and miss the fault. "
                    "The model must be retrained for this bearing.",
                )
            )
    if tuple(config.resonance_band_hz) != tuple(RESONANCE_BAND_HZ):
        issues.append(
            ConfigIssue(
                ERROR,
                f"This machine's resonance band {tuple(config.resonance_band_hz)} Hz differs from the model's "
                f"{tuple(RESONANCE_BAND_HZ)} Hz. Choosing the band for a new machine is not built yet.",
            )
        )
    if config.rpm_source == "fixed":
        issues.append(
            ConfigIssue(
                WARNING,
                "Shaft speed is assumed constant, not measured. The model keeps inner- and outer-ring labels right "
                "only while the rpm it is given is within about 1% of the true speed (about 70-90% right at 3% off).",
            )
        )
    elif config.rpm_source != "measured":
        issues.append(ConfigIssue(ERROR, f"rpm_source must be 'measured' or 'fixed', not {config.rpm_source!r}."))
    return issues


def has_errors(issues):
    return any(issue.level == ERROR for issue in issues)
