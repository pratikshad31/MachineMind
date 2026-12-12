"""Full model comparison with stratified 5-fold CV on TRAIN only.
Covers: model comparison, engineered-feature ablation, SMOTE (inside folds).
Selection rule (stated in advance): best mean PR-AUC; among configs within one
standard deviation of the best, choose the simplest (then no SMOTE)."""
import json
import warnings

import pandas as pd
from sklearn.metrics import make_scorer, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_validate

from machinemind.config import RANDOM_SEED, REPORTS_DIR
from machinemind.ml.features import get_xy
from machinemind.ml.models import COMPLEXITY, available_models, build_pipeline
from machinemind.ml.split import load_split

SCORING = {"pr_auc": "average_precision", "roc_auc": "roc_auc",
           "precision": make_scorer(precision_score, zero_division=0),
           "recall": make_scorer(recall_score)}


def configs():
    out = [(m, eng, False) for m in available_models() for eng in (False, True)]
    out += [(m, True, True) for m in ("logreg", "rf")]  # SMOTE experiment
    return out


def main() -> None:
    warnings.filterwarnings("ignore", category=UserWarning)
    X, y = get_xy(load_split("train"))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    rows = []
    for model, eng, smote in configs():
        name = f"{model}_{'eng' if eng else 'base'}{'_smote' if smote else ''}"
        print("running", name, flush=True)
        res = cross_validate(build_pipeline(model, eng, smote), X, y, cv=cv,
                             scoring=SCORING, return_train_score=True, n_jobs=1)
        rows.append({
            "name": name, "model": model, "engineered": eng, "smote": smote,
            "pr_auc": res["test_pr_auc"].mean(), "pr_auc_std": res["test_pr_auc"].std(),
            "roc_auc": res["test_roc_auc"].mean(),
            "precision@0.5": res["test_precision"].mean(), "recall@0.5": res["test_recall"].mean(),
            "train_pr_auc": res["train_pr_auc"].mean(), "fit_s": res["fit_time"].mean()})
    t = pd.DataFrame(rows)
    t["gap"] = t.train_pr_auc - t.pr_auc

    print("\nCV on train (5 folds). precision/recall use the default 0.5 threshold.")
    cols = ["name", "pr_auc", "pr_auc_std", "roc_auc", "precision@0.5", "recall@0.5", "gap", "fit_s"]
    print(t.sort_values("pr_auc", ascending=False)[cols].round(3).to_string(index=False))

    print("\nAblation (engineered minus base, PR-AUC):")
    for m in t.model.unique():
        a = t[(t.model == m) & t.engineered & ~t.smote].pr_auc.iloc[0]
        b = t[(t.model == m) & ~t.engineered & ~t.smote].pr_auc.iloc[0]
        print(f"  {m:7s} {a - b:+.3f}")

    best = t.loc[t.pr_auc.idxmax()]
    eligible = t[t.pr_auc >= best.pr_auc - best.pr_auc_std].copy()
    eligible["cx"] = eligible.model.map(COMPLEXITY)
    sel = eligible.sort_values(["cx", "smote", "pr_auc"], ascending=[True, True, False]).iloc[0]
    print(f"\nBest PR-AUC: {best['name']} ({best.pr_auc:.3f} +/- {best.pr_auc_std:.3f})")
    print(f"Selected (simplest within 1 std): {sel['name']} ({sel.pr_auc:.3f})")

    REPORTS_DIR.mkdir(exist_ok=True)
    out = {"results": t.round(5).to_dict(orient="records"),
           "selected": {"name": sel["name"], "model": sel.model,
                        "engineered": bool(sel.engineered), "smote": bool(sel.smote)}}
    (REPORTS_DIR / "phase3_comparison.json").write_text(json.dumps(out, indent=2))
    print("saved reports/phase3_comparison.json")


if __name__ == "__main__":
    main()