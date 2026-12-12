"""Isolation Forest on reference (train) data + reference statistics for per-feature deviations."""
import json

import joblib

from machinemind.config import MODELS_DIR, REPORTS_DIR
from machinemind.data_io import TARGET
from machinemind.ml.anomaly import fit_anomaly_model, reference_stats, score_anomalies
from machinemind.ml.evaluate import ranking_metrics
from machinemind.ml.split import load_split


def main() -> None:
    train, val = load_split("train"), load_split("val")
    bundle = fit_anomaly_model(train, flag_rate=0.03)
    s = score_anomalies(bundle, val)

    flagged = s.is_anomaly.to_numpy()
    y = val[TARGET].to_numpy()
    m = ranking_metrics(y, s.anomaly_score)
    report = {
        "flag_rate_train_target": bundle["flag_rate"],
        "flag_rate_val_observed": float(flagged.mean()),
        "score_vs_failure_pr_auc": m["pr_auc"], "score_vs_failure_roc_auc": m["roc_auc"],
        "failures_flagged": int((flagged & (y == 1)).sum()), "failures_total": int(y.sum()),
        "flagged_total": int(flagged.sum()),
        "note": "Isolation Forest is unsupervised; failures need not be outliers, so modest "
                "ranking of failures is expected and is not a defect.",
    }
    print(json.dumps(report, indent=2))

    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(bundle, MODELS_DIR / "anomaly_iforest.joblib")
    (MODELS_DIR / "reference_stats.json").write_text(json.dumps(reference_stats(train), indent=2))
    (REPORTS_DIR / "phase3_anomaly.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()