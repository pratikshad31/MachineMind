"""Fit the selected model on TRAIN, check calibration, choose threshold on VALIDATION,
save artefacts. The TEST set is touched only with --evaluate-test (do this once).

Usage:
  python scripts/train.py                      # train + validation only
  python scripts/train.py --evaluate-test      # final, one-time test evaluation
"""
import argparse
import json
import platform
import sys
from datetime import datetime, timezone

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.model_selection import StratifiedKFold

from machinemind.config import MODELS_DIR, RANDOM_SEED, REPORTS_DIR
from machinemind.data_io import MODE_FLAGS, TARGET
from machinemind.ml.evaluate import bootstrap_ci, choose_threshold, ranking_metrics, threshold_metrics
from machinemind.ml.features import INPUT_COLUMNS, feature_names, get_xy
from machinemind.ml.models import build_pipeline
from machinemind.ml.split import load_split

TEST_EVAL_PATH = REPORTS_DIR / "phase3_test_eval.json"


def jdump(obj, path):
    path.write_text(json.dumps(obj, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model"); ap.add_argument("--base-features", action="store_true")
    ap.add_argument("--smote", action="store_true")
    ap.add_argument("--evaluate-test", action="store_true")
    ap.add_argument("--allow-retest", action="store_true")
    args = ap.parse_args()

    if args.evaluate_test and TEST_EVAL_PATH.exists() and not args.allow_retest:
        print(f"{TEST_EVAL_PATH} exists: the test set was already used. "
              "Re-evaluating on it means tuning on it. Use --allow-retest only if you accept that.")
        return 1

    if args.model:
        sel = {"model": args.model, "engineered": not args.base_features, "smote": args.smote}
    else:
        sel = json.loads((REPORTS_DIR / "phase3_comparison.json").read_text())["selected"]
    name, eng, smote = sel["model"], sel["engineered"], sel["smote"]
    print("config:", sel)

    train, val, test = load_split("train"), load_split("val"), load_split("test")
    Xtr, ytr = get_xy(train); Xva, yva = get_xy(val)

    pipe = build_pipeline(name, eng, smote).fit(Xtr, ytr)
    p_val_raw = pipe.predict_proba(Xva)[:, 1]
    train_pr = ranking_metrics(ytr, pipe.predict_proba(Xtr)[:, 1])["pr_auc"]
    val_raw = ranking_metrics(yva, p_val_raw)
    print(f"overfitting check: train PR-AUC {train_pr:.3f} vs val PR-AUC {val_raw['pr_auc']:.3f}")

    # --- calibration: adopt only if it demonstrably helps (Brier -5% and PR-AUC not worse by >0.01)
    cands, calibrators = {"none": p_val_raw}, {}
    for method in ("sigmoid", "isotonic"):
        cal = CalibratedClassifierCV(
            estimator=build_pipeline(name, eng, smote), method=method,
            cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_SEED))
        cal.fit(Xtr, ytr)
        calibrators[method] = cal
        cands[method] = cal.predict_proba(Xva)[:, 1]
    cal_table = {k: ranking_metrics(yva, v) for k, v in cands.items()}
    print("\ncalibration comparison on validation:")
    print(pd.DataFrame(cal_table).T.round(4).to_string())
    best_cal = min(("sigmoid", "isotonic"), key=lambda k: cal_table[k]["brier"])
    helps = (cal_table[best_cal]["brier"] <= 0.95 * cal_table["none"]["brier"]
             and cal_table[best_cal]["pr_auc"] >= cal_table["none"]["pr_auc"] - 0.01)
    chosen = best_cal if helps else "none"
    final = calibrators[chosen] if helps else pipe
    print(f"calibration adopted: {chosen}")

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", label="perfect")
    for k, p in cands.items():
        frac, mean_pred = calibration_curve(yva, p, n_bins=5, strategy="quantile")
        ax.plot(mean_pred, frac, marker="o", label=k)
    ax.set_xlabel("mean predicted probability"); ax.set_ylabel("observed failure fraction")
    ax.set_title("Calibration (validation, 5 quantile bins)"); ax.legend()
    REPORTS_DIR.mkdir(exist_ok=True)
    fig.tight_layout(); fig.savefig(REPORTS_DIR / "phase3_calibration.png", dpi=120)

    # --- threshold on validation
    p_val = cands[chosen]
    thr, rule = choose_threshold(yva, p_val, min_recall=0.90)
    val_m = {**ranking_metrics(yva, p_val), **threshold_metrics(yva, p_val, thr)}
    print(f"\nthreshold {thr:.4f} ({rule})")
    print({k: round(v, 4) if isinstance(v, float) else v for k, v in val_m.items()})

    # --- save artefacts
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(final, MODELS_DIR / "failure_model.joblib")
    joblib.dump(pipe, MODELS_DIR / "failure_explain_pipeline.joblib")  # uncalibrated, used for SHAP
    meta = {
        "model": name, "engineered_features": eng, "smote": smote, "calibration": chosen,
        "threshold": thr, "threshold_rule": rule, "seed": RANDOM_SEED,
        "input_columns": INPUT_COLUMNS, "model_feature_names": feature_names(pipe),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "train_rows": len(train), "train_failures": int(ytr.sum()),
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                     "numpy": np.__version__, "pandas": pd.__version__},
        "validation_metrics": val_m, "train_pr_auc": train_pr,
        "data_note": "Trained on synthetic AI4I 2020 data; results do not demonstrate real-world performance.",
    }

    if args.evaluate_test:
        Xte, yte = get_xy(test)
        p_te = final.predict_proba(Xte)[:, 1]
        te_m = {**ranking_metrics(yte, p_te), **threshold_metrics(yte, p_te, thr)}
        ci = bootstrap_ci(yte, p_te, thr)
        meta["test_metrics"], meta["test_bootstrap_95ci"] = te_m, ci
        jdump({"metrics": te_m, "bootstrap_95ci": ci, "config": sel}, TEST_EVAL_PATH)
        print("\nTEST (used once):")
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in te_m.items()})
        print("95% bootstrap CI:", {k: [round(x, 3) for x in v] for k, v in ci.items()})

        res = test.assign(risk_probability=p_te)
        fn = res[(res[TARGET] == 1) & (res.risk_probability < thr)]
        fn.to_csv(REPORTS_DIR / "phase3_false_negatives.csv", index=False)
        print(f"\nfalse negatives: {len(fn)} of {int(yte.sum())} test failures")
        # mode flags are used for ANALYSIS only, never as features
        print("failure modes among missed failures:\n", fn[MODE_FLAGS].sum().to_string())
        print("failure modes among all test failures:\n", res[res[TARGET] == 1][MODE_FLAGS].sum().to_string())
    jdump(meta, MODELS_DIR / "failure_model_meta.json")
    print("\nsaved models/failure_model.joblib, failure_explain_pipeline.joblib, failure_model_meta.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())