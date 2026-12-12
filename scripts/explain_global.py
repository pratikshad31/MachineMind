"""Global SHAP importance + three local plain-language explanations (validation rows)."""
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np

from machinemind.config import MODELS_DIR, REPORTS_DIR, RANDOM_SEED
from machinemind.ml.explain import build_explainer, explain_row, shap_matrix
from machinemind.ml.features import get_xy
from machinemind.ml.split import load_split


def main() -> None:
    pipe = joblib.load(MODELS_DIR / "failure_explain_pipeline.joblib")
    Xtr, _ = get_xy(load_split("train"))
    Xva, yva = get_xy(load_split("val"))

    explainer, names = build_explainer(pipe, Xtr.sample(500, random_state=RANDOM_SEED))
    print("explainer:", type(explainer).__name__)

    sample = Xva.sample(300, random_state=RANDOM_SEED)
    sv = shap_matrix(pipe, explainer, sample)
    importance = dict(sorted(zip(names, np.abs(sv).mean(axis=0).tolist()), key=lambda kv: kv[1]))
    for k, v in reversed(importance.items()):
        print(f"{k:16s} {v:.4f}")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(list(importance), list(importance.values()))
    ax.set_xlabel("mean |SHAP| (model-output units; see note)")
    ax.set_title("Global feature importance (300 validation rows)")
    fig.tight_layout(); fig.savefig(REPORTS_DIR / "phase3_shap_global.png", dpi=120)
    (REPORTS_DIR / "phase3_shap_global.json").write_text(json.dumps(importance, indent=2))

    proba = pipe.predict_proba(Xva)[:, 1]
    print("\nLocal explanations for the 3 highest-scoring validation rows:")
    for i in np.argsort(-proba)[:3]:
        print(f"\nrow {i}: score {proba[i]:.3f}, true label {int(yva.iloc[i])}")
        for e in explain_row(pipe, explainer, names, Xva.iloc[[i]]):
            print("  -", e["text"])


if __name__ == "__main__":
    main()