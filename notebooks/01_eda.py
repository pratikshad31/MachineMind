# %% [markdown]
# # 01 - EDA and leakage audit (AI4I 2020)
# Goal: verify what we *believe* about the dataset before modelling.
# Dataset: AI4I 2020 Predictive Maintenance Dataset, UCI, CC BY 4.0. Synthetic data.

# %%
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from machinemind.config import REPORTS_DIR
from machinemind.data_io import (
    IDENTIFIERS, MODE_FLAGS, SENSOR_FEATURES, TARGET, load_ai4i,
)

pd.set_option("display.width", 140)
df = load_ai4i()
audit = {}  # collects measured facts, saved to reports/phase1_audit.json at the end
df.head()

# %% [markdown]
# ## 1. Structure and data quality

# %%
print("shape:", df.shape)
print(df.dtypes)
audit["n_rows"], audit["n_cols"] = df.shape

# %%
missing = df.isna().sum()
print("missing values per column:\n", missing[missing > 0] if missing.any() else "none")
audit["total_missing"] = int(missing.sum())

dup_rows = int(df.duplicated().sum())
dup_ids = int(df["udi"].duplicated().sum())
dup_product_ids = int(df["product_id"].duplicated().sum())
print(f"duplicate rows: {dup_rows}, duplicate UDI: {dup_ids}, "
      f"repeated Product ID values: {dup_product_ids}")
audit.update(duplicate_rows=dup_rows, duplicate_udi=dup_ids,
             repeated_product_id=dup_product_ids)

# %%
df[SENSOR_FEATURES].describe().T

# %%
# Physical plausibility: are Kelvin temperatures sane? Any negative torque or wear?
print("air temp range:", df.air_temp_k.min(), df.air_temp_k.max())
print("process temp range:", df.process_temp_k.min(), df.process_temp_k.max())
print("negative torque rows:", int((df.torque_nm < 0).sum()))
print("process temp <= air temp rows:", int((df.process_temp_k <= df.air_temp_k).sum()))

# %% [markdown]
# ## 2. Identifiers, time and machine identity
# Claim to verify: there is no timestamp and no machine ID. Product ID is a variant code.

# %%
print("columns:", list(df.columns))
print("Is UDI just a row counter?", (df.udi.diff().dropna() == 1).all())
print("Product ID prefix vs Type agree?",
      (df.product_id.str[0] == df.type).all())
print("unique product_ids:", df.product_id.nunique(), "of", len(df), "rows")
# Conclusion to confirm in your own words: rows are independent observations.

# %% [markdown]
# ## 3. Target and class balance

# %%
vc = df[TARGET].value_counts()
rate = df[TARGET].mean()
print(vc, f"\nfailure rate: {rate:.4%}")
audit.update(n_failures=int(vc.get(1, 0)), failure_rate=float(rate))

print("\nfailure rate by Type:")
by_type = df.groupby("type")[TARGET].agg(["count", "sum", "mean"])
print(by_type)
audit["failure_by_type"] = by_type.round(5).reset_index().to_dict(orient="records")

# %% [markdown]
# ## 4. Leakage audit
# **Rule:** TWF, HDF, PWF, OSF, RNF describe *why* a failure happened. They are
# determined by (or alongside) the label, so they must never be model features.
# Identifiers (UDI, Product ID) carry no physical signal and are dropped.

# %%
print("Mode flag counts:\n", df[MODE_FLAGS].sum())
audit["mode_flag_counts"] = {c: int(df[c].sum()) for c in MODE_FLAGS}

# Demonstration of the leak: how well do the flags alone "predict" failure?
any_flag = (df[MODE_FLAGS].sum(axis=1) > 0).astype(int)
print("\nCrosstab: machine_failure vs (any mode flag set)")
print(pd.crosstab(df[TARGET], any_flag, rownames=["machine_failure"], colnames=["any_flag"]))

# %%
# Consistency audit between the label and the flags
fail_no_flag = df[(df[TARGET] == 1) & (any_flag == 0)]
flag_no_fail = df[(df[TARGET] == 0) & (any_flag == 1)]
print("failure=1 but NO mode flag set:", len(fail_no_flag))
print("failure=0 but a mode flag IS set:", len(flag_no_fail))
audit["failure_without_flag"] = int(len(fail_no_flag))
audit["flag_without_failure"] = int(len(flag_no_fail))

print("\nRows with failure=0 and a flag set (inspect):")
display_cols = ["udi", "type"] + MODE_FLAGS + [TARGET]
print(flag_no_fail[display_cols].head(20))

# %%
# Rows with multiple modes at once
n_modes = df[MODE_FLAGS].sum(axis=1)
print("number of simultaneous modes among failures:")
print(n_modes[df[TARGET] == 1].value_counts().sort_index())

# %% [markdown]
# ## 5. Do the failure labels follow simple rules?
# The dataset documentation describes rule-like generation. **These are hypotheses
# we test, not facts we assume.** Thresholds below come from the dataset description
# (verify them against the UCI page): HDF: (process - air temp) < 8.6 K and rpm < 1380;
# PWF: power < 3500 W or > 9000 W; OSF: tool wear x torque above 11000 (L), 12000 (M),
# 13000 (H) minNm; TWF: tool wear in roughly 200-240 min window (randomised); RNF: random (0.1%).

# %%
df = df.copy()
df["temp_diff_k"] = df.process_temp_k - df.air_temp_k
df["power_w"] = df.torque_nm * df.rot_speed_rpm * 2 * np.pi / 60
df["wear_x_torque"] = df.tool_wear_min * df.torque_nm

osf_thr = df["type"].map({"L": 11000, "M": 12000, "H": 13000})
rules = {
    "hdf": (df.temp_diff_k < 8.6) & (df.rot_speed_rpm < 1380),
    "pwf": (df.power_w < 3500) | (df.power_w > 9000),
    "osf": df.wear_x_torque > osf_thr,
}
for mode, rule in rules.items():
    ct = pd.crosstab(rule.rename("rule_fires"), df[mode].rename("flag"))
    print(f"\n{mode.upper()}: rule vs flag")
    print(ct)
    tp = int(((rule) & (df[mode] == 1)).sum())
    print(f"  flag=1: {int(df[mode].sum())}, rule catches {tp}; rule fires but flag=0: "
          f"{int((rule & (df[mode] == 0)).sum())}")
    audit[f"rule_{mode}"] = {"flag_total": int(df[mode].sum()), "rule_and_flag": tp,
                             "rule_only": int((rule & (df[mode] == 0)).sum())}

# %%
# TWF: where does tool wear sit for TWF rows?
print(df.loc[df.twf == 1, "tool_wear_min"].describe())

# %% [markdown]
# **Interpretation to write in your own words after running:**
# - How closely do the rules reproduce the flags?
# - What does that imply for a tree-based model on engineered features
#   (power, temp difference, wear x torque)? Expect very high scores. That is a
#   property of synthetic rule-generated labels, not evidence of real-world performance.

# %% [markdown]
# ## 6. Feature distributions: failures vs non-failures

# %%
fig, axes = plt.subplots(2, 3, figsize=(14, 7))
cols = SENSOR_FEATURES + ["power_w"]
for ax, col in zip(axes.ravel(), cols):
    ax.hist(df.loc[df[TARGET] == 0, col], bins=40, alpha=0.6, density=True, label="no failure")
    ax.hist(df.loc[df[TARGET] == 1, col], bins=40, alpha=0.6, density=True, label="failure")
    ax.set_title(col)
axes[0, 0].legend()
plt.tight_layout()
REPORTS_DIR.mkdir(exist_ok=True)
plt.savefig(REPORTS_DIR / "eda_distributions.png", dpi=120)
plt.show()

# %%
# Correlations among sensor features and engineered candidates (not with leaky flags)
corr_cols = SENSOR_FEATURES + ["temp_diff_k", "power_w", "wear_x_torque", TARGET]
corr = df[corr_cols].corr()
fig, ax = plt.subplots(figsize=(8, 6))
im = ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
ax.set_xticks(range(len(corr_cols)), corr_cols, rotation=60, ha="right")
ax.set_yticks(range(len(corr_cols)), corr_cols)
fig.colorbar(im)
plt.tight_layout()
plt.savefig(REPORTS_DIR / "eda_correlation.png", dpi=120)
plt.show()
corr[TARGET].sort_values()

# %% [markdown]
# ## 7. Decisions recorded (feature policy)

# %%
policy = {
    "target": TARGET,
    "dropped_identifiers": IDENTIFIERS,
    "forbidden_leakage_features": MODE_FLAGS,
    "base_features": SENSOR_FEATURES + ["type"],
    "engineered_candidates": {
        "temp_diff_k": "process - air temperature; heat-dissipation proxy",
        "power_w": "torque * rpm * 2*pi/60; mechanical power",
        "wear_x_torque": "tool wear * torque; strain proxy",
    },
}
audit["feature_policy"] = policy
(REPORTS_DIR / "phase1_audit.json").write_text(json.dumps(audit, indent=2))
print("saved", REPORTS_DIR / "phase1_audit.json")