"""The classifiers that take part in model selection, with the settings each is allowed to tune.

To add a model: append a Candidate. complexity is a rank (1 = simplest) used only to break ties.
"""

from collections import namedtuple

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier         
Candidate = namedtuple("Candidate", ["name", "estimator", "parameter_grid", "complexity"])

RANDOM_STATE = 0


def candidate_models():
    return [
        Candidate(
            "logistic regression",
            make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)),
            {"logisticregression__C": [0.01, 0.1, 1, 10]},
            complexity=1,
        ),
        Candidate(
            "k-nearest neighbours",
            make_pipeline(StandardScaler(), KNeighborsClassifier()),
            {"kneighborsclassifier__n_neighbors": [5, 15, 31]},
            complexity=2,
        ),
        Candidate(
            "SVM (RBF kernel)",
            make_pipeline(StandardScaler(), SVC(class_weight="balanced")),
            {"svc__C": [0.1, 1, 10], "svc__gamma": ["scale", 0.01, 0.1]},
            complexity=3,
        ),
        Candidate(
            "random forest",
            RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample", random_state=RANDOM_STATE),
            {"max_depth": [3, 6, None], "min_samples_leaf": [1, 5]},
            complexity=4,
        ),
         Candidate(
            "decision tree",
            DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE),
            {"max_depth": [2, 3, 5]},
            complexity=2,
        ),
    ]
def candidate_by_name(name):
    """The candidate with this name; an unknown name is refused, with the valid names listed."""
    candidates = {candidate.name: candidate for candidate in candidate_models()}
    if name not in candidates:
        raise ValueError(f"Unknown model {name!r}. Choose from {sorted(candidates)}")
    return candidates[name]

