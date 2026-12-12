
"""Model registry: the single place where candidate models are defined."""
from __future__ import annotations

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from machinemind.config import RANDOM_SEED
from machinemind.ml.features import build_model_pipeline, build_preprocessor

NEEDS_SCALING = {"logreg"}

COMPLEXITY = {
    "logreg": 1,
    "tree": 2,
    "rf": 3,
    "hgb": 4,
    "xgb": 4,
}


def xgboost_available() -> bool:
    try:
        import xgboost
        return True
    except ImportError:
        return False


def available_models() -> list[str]:
    names = ["logreg", "tree", "rf", "hgb"]
    return names + (["xgb"] if xgboost_available() else [])


def make_estimator(name: str, balanced: bool = True):
    cw = "balanced" if balanced else None

    if name == "logreg":
        return LogisticRegression(class_weight=cw, max_iter=2000)

    if name == "tree":
        return DecisionTreeClassifier(
            max_depth=5,
            class_weight=cw,
            random_state=RANDOM_SEED,
        )

    if name == "rf":
        return RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=2,
            n_jobs=2,
            random_state=RANDOM_SEED,
            class_weight="balanced_subsample" if balanced else None,
        )

    if name == "hgb":
        return HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.1,
            class_weight=cw,
            random_state=RANDOM_SEED,
        )

    if name == "xgb":
        from xgboost import XGBClassifier

        return XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.1,
            subsample=0.8,
            tree_method="hist",
            eval_metric="logloss",
            n_jobs=2,
            random_state=RANDOM_SEED,
            scale_pos_weight=28.0 if balanced else 1.0,
        )

    raise ValueError(f"unknown model: {name}")


def build_pipeline(
    name: str,
    engineered: bool = True,
    smote: bool = False,
):
    scale = name in NEEDS_SCALING
    estimator = make_estimator(name, balanced=not smote)

    if not smote:
        return build_model_pipeline(estimator, engineered, scale)

    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline

    # Flatten preprocessing steps so they are not nested Pipelines.
    preprocessor = build_preprocessor(engineered, scale)

    steps = list(preprocessor.steps)

    # SMOTE runs only on the training fold during cross-validation.
    steps.extend([
        ("smote", SMOTE(random_state=RANDOM_SEED)),
        ("model", estimator),
    ])

    return ImbPipeline(steps)
