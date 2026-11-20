"""Compare classifiers fairly: same features, same folds, settings tuned without seeing the held-out load.

Nested protocol. For each held-out load (outer fold), the settings of a model are tuned on the remaining loads
only, with one inner fold per remaining load. The held-out load is scored once, with the tuned model.
"""

from collections import namedtuple

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, LeaveOneGroupOut

from machineguard.config import CLASS_ORDER

# TunedResult = namedtuple("TunedResult", ["macro_f1", "confusion", "best_parameters"])
TunedResult = namedtuple("TunedResult", ["macro_f1", "confusion", "best_parameters", "predicted"])
ModelSummary = namedtuple(
    "ModelSummary", ["name", "complexity", "fold_scores", "mean_f1", "fold_std", "faults_called_normal", "parameters"]
)


def evaluate_tuned(window_table, feature_names, held_out_load, candidate):
    """Tune the candidate on the other loads, then score it on the held-out load."""
    train = window_table[window_table["load_hp"] != held_out_load]
    test = window_table[window_table["load_hp"] == held_out_load]

    search = GridSearchCV(candidate.estimator, candidate.parameter_grid, cv=LeaveOneGroupOut(), scoring="f1_macro")
    search.fit(train[feature_names], train["fault_type"], groups=train["load_hp"])

    predicted = search.predict(test[feature_names])
    macro_f1 = f1_score(test["fault_type"], predicted, labels=CLASS_ORDER, average="macro", zero_division=0)
    matrix = confusion_matrix(test["fault_type"], predicted, labels=CLASS_ORDER)
    # return TunedResult(macro_f1, matrix, search.best_params_)
    return TunedResult(macro_f1, matrix, search.best_params_, predicted)


def compare_models(window_table, feature_names, held_out_loads, candidates):
    """One ModelSummary per candidate, scored on every held-out load."""
    summaries = []
    for candidate in candidates:
        results = [evaluate_tuned(window_table, feature_names, load, candidate) for load in held_out_loads]
        scores = [result.macro_f1 for result in results]
        summaries.append(
            ModelSummary(
                name=candidate.name,
                complexity=candidate.complexity,
                fold_scores=scores,
                mean_f1=float(np.mean(scores)),
                fold_std=float(np.std(scores, ddof=1)),
                faults_called_normal=sum(faults_called_normal(result.confusion) for result in results),
                parameters=[result.best_parameters for result in results],
            )
        )
    return summaries


def faults_called_normal(confusion):
    """Windows of a real fault that were predicted Normal: the dangerous mistake, a missed fault."""
    normal = CLASS_ORDER.index("Normal")
    return int(sum(confusion[row, normal] for row in range(len(CLASS_ORDER)) if row != normal))


def choose_model(summaries):
    """Rule fixed in advance: models within one fold-spread of the best mean are tied; the simplest tied model wins.

    Returns (chosen summary, list of tied summaries).
    """
    best = max(summaries, key=lambda summary: summary.mean_f1)
    tied = [summary for summary in summaries if summary.mean_f1 >= best.mean_f1 - best.fold_std]
    chosen = min(tied, key=lambda summary: (summary.faults_called_normal, summary.complexity, -summary.mean_f1))
    return chosen, tied
