import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from machineguard.models.candidates import Candidate, candidate_by_name, candidate_models
from machineguard.models.comparison import (
    ModelSummary,
    choose_model,
    compare_models,
    evaluate_tuned,
    faults_called_normal,
)

CLASSES = ["Normal", "B", "IR", "OR"]


def make_table(per_class_per_load=40, seed=0):
    rng = np.random.default_rng(seed)
    parts = []
    for load in (0, 1, 2):
        for class_index, fault_type in enumerate(CLASSES):
            size = per_class_per_load
            parts.append(
                pd.DataFrame(
                    {
                        "a": (class_index // 2) * 4 + rng.normal(scale=0.5, size=size),
                        "b": (class_index % 2) * 4 + rng.normal(scale=0.5, size=size),
                        "fault_type": fault_type,
                        "load_hp": load,
                    }
                )
            )
    return pd.concat(parts, ignore_index=True)


def summary(name, complexity, mean_f1, fold_std, missed=0):
    return ModelSummary(name, complexity, [mean_f1], mean_f1, fold_std, missed, [])


def logistic_candidate():
    return Candidate(
        "logistic",
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        {"logisticregression__C": [0.1, 1]},
        1,
    )


def test_compare_models_scores_every_candidate_on_every_load():
    summaries = compare_models(make_table(), ["a", "b"], [0, 1, 2], [logistic_candidate()])

    assert len(summaries) == 1
    assert len(summaries[0].fold_scores) == 3
    assert summaries[0].mean_f1 > 0.9


def test_evaluate_tuned_gives_one_prediction_per_held_out_window():
    table = make_table()

    result = evaluate_tuned(table, ["a", "b"], held_out_load=2, candidate=logistic_candidate())

    assert len(result.predicted) == (table["load_hp"] == 2).sum()


def test_faults_called_normal_counts_only_faults_predicted_as_normal():
    confusion = np.array([[10, 0, 0, 0], [3, 7, 0, 0], [1, 0, 9, 0], [0, 2, 0, 8]])

    assert faults_called_normal(confusion) == 4


def test_choose_model_prefers_the_simplest_of_the_tied_models():
    summaries = [summary("forest", 4, 0.90, 0.03), summary("logistic", 1, 0.88, 0.03), summary("weak", 2, 0.60, 0.03)]

    chosen, tied = choose_model(summaries)

    assert chosen.name == "logistic"
    assert {item.name for item in tied} == {"forest", "logistic"}


def test_choose_model_takes_the_best_when_the_gap_is_larger_than_the_spread():
    summaries = [summary("forest", 4, 0.90, 0.01), summary("logistic", 1, 0.80, 0.01)]

    chosen, _ = choose_model(summaries)

    assert chosen.name == "forest"


def test_choose_model_prefers_fewer_missed_faults_among_the_tied_models():
    summaries = [summary("knn", 3, 0.96, 0.02, missed=6), summary("forest", 5, 0.98, 0.02, missed=0)]

    chosen, _ = choose_model(summaries)

    assert chosen.name == "forest"


def test_every_candidate_has_a_unique_name_and_a_parameter_grid():
    candidates = candidate_models()

    assert len({candidate.name for candidate in candidates}) == len(candidates)
    assert all(candidate.parameter_grid for candidate in candidates)


def test_the_decision_tree_that_judged_the_features_is_also_a_candidate():
    assert "decision tree" in [candidate.name for candidate in candidate_models()]


def test_a_candidate_can_be_found_by_name_and_an_unknown_name_is_refused():
    assert candidate_by_name("random forest").name == "random forest"
    with pytest.raises(ValueError):
        candidate_by_name("no such model")