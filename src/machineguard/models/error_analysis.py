"""Where does a model go wrong? Group its mistakes by the condition each window came from."""

import pandas as pd

CONDITION_COLUMNS = ["fault_type", "size_in", "or_position"]


def errors_by_condition(window_table, predicted):
    """One row per (fault type, fault size, OR position): windows, wrong, error_rate, mostly_called.

    mostly_called is the label the model gave most often to the wrong windows ("-" when there were none).
    Rows are sorted with the highest error rate first.
    """
    table = window_table[CONDITION_COLUMNS].copy()
    table["predicted"] = list(predicted)
    table["is_wrong"] = table["predicted"] != table["fault_type"]

    rows = []
    for condition, group in table.groupby(CONDITION_COLUMNS, sort=False):
        wrong = group[group["is_wrong"]]
        rows.append(
            {
                **dict(zip(CONDITION_COLUMNS, condition)),
                "windows": len(group),
                "wrong": len(wrong),
                "error_rate": len(wrong) / len(group),
                "mostly_called": wrong["predicted"].value_counts().idxmax() if len(wrong) else "-",
            }
        )
    return pd.DataFrame(rows).sort_values("error_rate", ascending=False, ignore_index=True)