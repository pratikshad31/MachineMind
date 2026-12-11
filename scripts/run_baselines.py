"""Baseline models, evaluated with stratified 5-fold CV on the TRAIN split only.

Validation and test sets are NOT used here. The default 0.5 threshold is used
for precision/recall/F1; proper threshold selection happens in Phase 3.
Note: sklearn's cross_validate calls validation folds "test_*"; these are CV
validation folds, not our held-out test set.
"""
import json
import warnings

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.tree import DecisionTreeClassifier

from machinemind.config import RANDOM_SEED, REPORTS_DIR
from machinemind.ml.features import build_model_pipeline, get_xy
from machinemind.ml.split import load_split

SCORING = {
    "pr_auc": "average_precision",
    "roc_auc": "roc_auc",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score),
    "f1": make_scorer(f1_score, zero_division=0),
}

CONFIGS = {
    "dummy_prior": (DummyClassifier(strategy="prior"), False, False),
    "logreg_base": (LogisticRegression(class_weight="balanced", max_iter=2000), False, True),
    "logreg_engineered": (LogisticRegression(class_weight="balanced", max_iter=2000), True, True),
    "tree_d5_base": (DecisionTreeClassifier(max_depth=5, class_weight="balanced",
                                            random_state=RANDOM_SEED), False, False),
    "tree_d5_engineered": (DecisionTreeClassifier(max_depth=5, class_weight="balanced",
                                                  random_state=RANDOM_SEED), True, False),
}


def main() -> None:
    warnings.filterwarnings("ignore", category=UserWarning)
    X, y = get_xy(load_split("train"))
    print(f"train rows: {len(X)}, failures: {int(y.sum())} ({y.mean():.3%})")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

    rows, raw = [], {}
    for name, (est, engineered, scale) in CONFIGS.items():
        pipe = build_model_pipeline(est, use_engineered=engineered, scale=scale)
        res = cross_validate(pipe, X, y, cv=cv, scoring=SCORING,
                             return_train_score=True, n_jobs=1)
        row = {"model": name}
        for m in SCORING:
            row[f"{m}"] = res[f"test_{m}"].mean()
            row[f"{m}_std"] = res[f"test_{m}"].std()
        row["fnr"] = 1 - row["recall"]
        row["train_pr_auc"] = res["train_pr_auc"].mean()
        row["pr_auc_gap"] = row["train_pr_auc"] - row["pr_auc"]
        rows.append(row)
        raw[name] = {k: float(v) for k, v in row.items() if k != "model"}

    table = pd.DataFrame(rows).set_index("model")
    show = ["pr_auc", "pr_auc_std", "roc_auc", "precision", "recall", "f1",
            "fnr", "train_pr_auc", "pr_auc_gap"]
    print("\n(CV mean over 5 folds, train split only, threshold 0.5)")
    print(table[show].round(3).to_string())
    print(f"\nPR-AUC of a no-skill classifier = prevalence = {y.mean():.3f}")

    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "phase2_baselines.json").write_text(json.dumps(raw, indent=2))
    print("saved reports/phase2_baselines.json")


if __name__ == "__main__":
    main()