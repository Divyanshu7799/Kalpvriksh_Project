import json

import pytest

from machineguard.features.bearing_frequencies import DEFECT_MULTIPLIERS
from machineguard.live.machine_config import (
    ERROR,
    WARNING,
    BearingGeometry,
    MachineConfig,
    check_config,
    defect_multipliers,
    has_errors,
    load_machine_config,
)

# The bearing the frozen model was trained on. Kept in the test so the live package stays source-neutral.
TRAINED_BEARING = BearingGeometry(balls=9, ball_diameter=0.3126, pitch_diameter=1.537, contact_angle_deg=0.0)
BUNDLE = {"sample_rate_hz": 12000}


def make_config(**changes):
    values = dict(
        name="test",
        geometry=TRAINED_BEARING,
        sample_rate_hz=12000,
        resonance_band_hz=(2500, 5500),
        rpm_source="measured",
    )
    return MachineConfig(**{**values, **changes})


def test_geometry_reproduces_the_multipliers_the_project_hard_codes():
    computed = defect_multipliers(TRAINED_BEARING)
    for name, expected in DEFECT_MULTIPLIERS.items():
        assert computed[name] == pytest.approx(expected, abs=1e-3)


def test_contact_angle_raises_the_outer_race_multiplier():
    tilted = BearingGeometry(9, 0.3126, 1.537, contact_angle_deg=30)
    assert defect_multipliers(tilted)["BPFO"] > defect_multipliers(TRAINED_BEARING)["BPFO"]


@pytest.mark.parametrize("values", [(2, 0.3, 1.5), (9, 0, 1.5), (9, 1.6, 1.5)])
def test_impossible_geometry_is_refused(values):
    with pytest.raises(ValueError):
        BearingGeometry(*values)


def test_the_training_machine_passes_with_no_issues():
    assert check_config(make_config(), BUNDLE) == []


def test_a_different_sample_rate_is_refused():
    issues = check_config(make_config(sample_rate_hz=48000), BUNDLE)
    assert has_errors(issues) and "48000" in issues[0].message


def test_a_different_bearing_is_refused_with_the_numbers():
    other = BearingGeometry(balls=8, ball_diameter=0.5, pitch_diameter=2.5)
    issues = check_config(make_config(geometry=other), BUNDLE)
    assert has_errors(issues) and any("BPFO" in issue.message for issue in issues)


def test_a_different_resonance_band_is_refused():
    assert has_errors(check_config(make_config(resonance_band_hz=(8000, 12000)), BUNDLE))


def test_a_fixed_speed_is_allowed_but_warned_about():
    issues = check_config(make_config(rpm_source="fixed"), BUNDLE)
    assert [issue.level for issue in issues] == [WARNING] and not has_errors(issues)


def test_an_unknown_rpm_source_is_an_error():
    assert [issue.level for issue in check_config(make_config(rpm_source="guess"), BUNDLE)] == [ERROR]


def test_a_config_file_round_trips(tmp_path):
    path = tmp_path / "machine.json"
    path.write_text(
        json.dumps(
            {
                "name": "m",
                "geometry": {"balls": 9, "ball_diameter": 0.3126, "pitch_diameter": 1.537},
                "sample_rate_hz": 12000,
                "resonance_band_hz": [2500, 5500],
                "rpm_source": "measured",
            }
        )
    )
    config = load_machine_config(path)
    assert config.geometry.balls == 9 and config.resonance_band_hz == (2500.0, 5500.0)


def test_a_config_file_missing_a_field_names_it(tmp_path):
    path = tmp_path / "machine.json"
    path.write_text(json.dumps({"name": "m"}))
    with pytest.raises(ValueError, match="geometry"):
        load_machine_config(path)


def test_a_config_file_that_is_not_json_is_refused(tmp_path):
    path = tmp_path / "machine.json"
    path.write_text("not json")
    with pytest.raises(ValueError, match="not valid JSON"):
        load_machine_config(path)
