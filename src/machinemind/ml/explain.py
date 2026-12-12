"""SHAP explanations on the model's transformed feature space, in plain language."""
from __future__ import annotations

import numpy as np

from machinemind.ml.features import add_engineered_features

FEATURE_LABELS = {
    "air_temp_k": ("air temperature", "K"),
    "process_temp_k": ("process temperature", "K"),
    "rot_speed_rpm": ("rotational speed", "rpm"),
    "torque_nm": ("torque", "Nm"),
    "tool_wear_min": ("tool wear", "min"),
    "temp_diff_k": ("process-minus-air temperature difference", "K"),
    "power_w": ("mechanical power (torque x speed)", "W"),
    "wear_x_torque": ("tool wear x torque", "min*Nm"),
}


def positive_class_values(sv) -> np.ndarray:
    """SHAP output shape differs across versions/models: list per class, (n,f,2), or (n,f)."""
    if isinstance(sv, list):
        return np.asarray(sv[1])
    sv = np.asarray(sv)
    return sv[:, :, 1] if sv.ndim == 3 else sv


def _shap(explainer, Xt):
    try:
        return explainer.shap_values(Xt, check_additivity=False)
    except TypeError:
        return explainer.shap_values(Xt)


def build_explainer(pipe, background_df):
    """Returns (explainer, feature_names). Picks the explainer by model type; tries
    TreeExplainer first and falls back to model-agnostic KernelExplainer
    (slower), because I have not verified that every tree model is supported."""
    import shap
    from sklearn.linear_model import LogisticRegression

    pre, est = pipe.named_steps["features"], pipe.named_steps["model"]
    names = list(pre.named_steps["columns"].get_feature_names_out())
    bg = pre.transform(background_df)
    if isinstance(est, LogisticRegression):
        return shap.LinearExplainer(est, bg), names
    try:
        explainer = shap.TreeExplainer(est)
        _shap(explainer, bg[:2])  # fail now, not later
        return explainer, names
    except Exception:
        background = shap.kmeans(bg, 25)
        return shap.KernelExplainer(lambda a: est.predict_proba(a)[:, 1], background), names


def shap_matrix(pipe, explainer, df) -> np.ndarray:
    Xt = pipe.named_steps["features"].transform(df)
    return positive_class_values(_shap(explainer, Xt))


def explain_row(pipe, explainer, names, row_df, top_k: int = 3) -> list[dict]:
    """Top-k contributions for ONE row (a 1-row DataFrame of raw input columns).
    Attribution describes this model's score, not physical causation."""
    sv = shap_matrix(pipe, explainer, row_df)[0]
    Xt = pipe.named_steps["features"].transform(row_df)[0]
    eng = add_engineered_features(row_df).iloc[0]
    out = []
    for i in np.argsort(-np.abs(sv))[:top_k]:
        name, direction = names[i], ("higher" if sv[i] > 0 else "lower")
        if name.startswith("type_"):
            is_it = "is" if Xt[i] == 1 else "is not"
            text = f"The machine quality variant {is_it} {name[-1]}, which contributed to a {direction} risk estimate."
            value = float(Xt[i])
        else:
            label, unit = FEATURE_LABELS.get(name, (name, ""))
            value = float(eng[name])
            text = f"{label.capitalize()} of {value:.1f} {unit} contributed to a {direction} risk estimate."
        out.append({"feature": name, "value": value, "shap": float(sv[i]),
                    "direction": direction, "text": text})
    return out