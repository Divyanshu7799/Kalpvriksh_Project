"""How much does a wrong shaft speed change the verdict? Summarise predictions made with a deliberately wrong rpm."""

import pandas as pd


def window_shares(predicted, true_label):
    """(share of windows predicted as the true class, share predicted as Normal)."""
    predicted = list(predicted)
    correct = sum(label == true_label for label in predicted) / len(predicted)
    normal = sum(label == "Normal" for label in predicted) / len(predicted)
    return correct, normal


def sensitivity_table(records):
    """Mean shares per fault type and rpm error (in percent), from records of one recording each.

    Each record is {"fault_type", "rpm_error_percent", "correct_share", "normal_share"}.
    """
    table = pd.DataFrame(records)
    summary = table.groupby(["fault_type", "rpm_error_percent"])[["correct_share", "normal_share"]].mean()
    return summary.reset_index()