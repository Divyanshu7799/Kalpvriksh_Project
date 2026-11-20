import pandas as pd

from machineguard.models.error_analysis import errors_by_condition


def make_windows():
    """Four 'IR 0.007' windows and two 'OR 0.021 @6' windows."""
    return pd.DataFrame(
        {
            "fault_type": ["IR"] * 4 + ["OR"] * 2,
            "size_in": ["0.007"] * 4 + ["0.021"] * 2,
            "or_position": ["-"] * 4 + ["@6"] * 2,
        }
    )


def test_counts_windows_and_wrong_windows_for_each_condition():
    predicted = ["IR", "IR", "IR", "B", "OR", "OR"]

    result = errors_by_condition(make_windows(), predicted).set_index("fault_type")

    assert result.loc["IR", "windows"] == 4
    assert result.loc["IR", "wrong"] == 1
    assert result.loc["IR", "error_rate"] == 0.25
    assert result.loc["OR", "wrong"] == 0


def test_names_the_label_most_often_given_to_the_wrong_windows():
    predicted = ["IR", "B", "B", "OR", "OR", "OR"]

    result = errors_by_condition(make_windows(), predicted).set_index("fault_type")

    assert result.loc["IR", "mostly_called"] == "B"
    assert result.loc["OR", "mostly_called"] == "-"


def test_lists_the_worst_condition_first():
    predicted = ["IR", "IR", "IR", "IR", "B", "B"]

    result = errors_by_condition(make_windows(), predicted)

    assert result.loc[0, "fault_type"] == "OR"