
"""In-process evaluation of the full investigation pipeline (template mode) on VALIDATION rows:
all validation failures + a random sample of non-failures, one investigation per row.
CAVEAT: the decision threshold was tuned on this same split, so alert rates are optimistic.
Usage: python scripts/eval_pipeline.py [--n-neg 100] [--review 5]"""

import argparse
import json
import time
from collections import Counter

import numpy as np
import pandas as pd

from machinemind.agent.checks import check_report, known_doc_ids
from machinemind.agent.report import InvestigationReport, render_markdown
from machinemind.agent.run import run_investigation
from machinemind.config import RANDOM_SEED, REPORTS_DIR
from machinemind.data_io import MODE_FLAGS, TARGET
from machinemind.ml.split import load_split
from machinemind.tools import Resources

BASE = ["validate_input", "predict", "detect_anomalies", "explain", "assess_risk"]
INVEST = ["investigate_measurements", "retrieve_docs", "retrieve_similar"]
END = ["validate_evidence", "generate_report"]

# Assumed mapping of failure modes to hints. RNF is random, so excluded.
MODE_TO_HINTS = {
    "twf": {"tool_wear_load"},
    "hdf": {"heat_dissipation"},
    "pwf": {"power_anomaly"},
    "osf": {"overload", "tool_wear_load"},
}


def wilson(k: int, n: int, z: float = 1.96) -> list:
    if n == 0:
        return [None, None]

    p = k / n
    d = 1 + z * z / n
    c = k / n + z * z / (2 * n)
    h = z * (
        (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5
    )

    return [round((c - h) / d, 3), round((c + h) / d, 3)]


def rate(k: int, n: int) -> dict:
    return {
        "k": k,
        "n": n,
        "rate": round(k / n, 3) if n else None,
        "wilson95": wilson(k, n),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-neg", type=int, default=100)
    ap.add_argument(
        "--review",
        type=int,
        default=0,
        help="write K failure + K non-failure reports for manual review",
    )
    a = ap.parse_args()

    t0 = time.perf_counter()
    res = Resources()
    load_s = time.perf_counter() - t0

    val = load_split("val")

    sel = pd.concat([
        val[val[TARGET] == 1],
        val[val[TARGET] == 0].sample(
            a.n_neg, random_state=RANDOM_SEED
        ),
    ]).reset_index(drop=True)

    t0 = time.perf_counter()
    run_investigation(sel.iloc[[0]], res)
    cold_s = time.perf_counter() - t0

    known = known_doc_ids()
    records = []
    reports = []

    for i in range(len(sel)):
        row = sel.iloc[i]
        out = run_investigation(sel.iloc[[i]], res)

        assert out["status"] == "ok", out["errors"]

        rep = out["report"]
        trace = out["trace"]

        p = rep["prediction"]
        an = rep["anomaly"]

        expected_trig = bool(
            p["above_threshold"]
            or p["risk_category"] in ("elevated", "high")
            or an["flagged"]
        )

        records.append({
            "label": int(row[TARGET]),
            "modes": {m: int(row[m]) for m in MODE_FLAGS},
            "triggered": "retrieve_docs" in trace,
            "routing_ok": (
                trace == BASE + (INVEST if expected_trig else []) + END
            ),
            "problems": check_report(rep, known),
            "level": rep["uncertainty"]["evidence_level"],
            "hints": [c["hint"] for c in rep["possible_causes"]],
            "n_sources": len(rep["sources"]),
            "warnings": rep["uncertainty"]["warnings"],
            "timings": out["timings"],
        })

        reports.append(rep)

    fails = [r for r in records if r["label"] == 1]
    negs = [r for r in records if r["label"] == 0]

    node_t = {}

    for r in records:
        for k, v in r["timings"].items():
            node_t.setdefault(k, []).append(v)

    totals = [sum(r["timings"].values()) for r in records]

    summary = {
        "config": {
            "split": "validation (threshold tuned here: optimistic)",
            "mode": "template",
            "n_failures": len(fails),
            "n_non_failures": len(negs),
        },
        "resources_load_s": round(load_s, 2),
        "cold_start_investigation_s": round(cold_s, 2),
        "routing_violations": sum(
            not r["routing_ok"] for r in records
        ),
        "report_check_failures": sum(
            bool(r["problems"]) for r in records
        ),
        "report_check_examples": [
            p for r in records for p in r["problems"]
        ][:5],
        "investigated": {
            "failures": rate(
                sum(r["triggered"] for r in fails), len(fails)
            ),
            "non_failures": rate(
                sum(r["triggered"] for r in negs), len(negs)
            ),
        },
        "evidence_levels": {
            "failures": dict(
                Counter(r["level"] for r in fails)
            ),
            "non_failures": dict(
                Counter(r["level"] for r in negs)
            ),
        },
        "retrieval_unavailable": sum(
            any("retrieval unavailable" in w for w in r["warnings"])
            for r in records
        ),
        "explanations_unavailable": sum(
            any("SHAP explanation unavailable" in w for w in r["warnings"])
            for r in records
        ),
        "triggered_without_sources": sum(
            r["triggered"] and r["n_sources"] == 0
            for r in records
        ),
        "hint_alignment": {
            m: {
                "n": sum(r["modes"][m] for r in records),
                "investigated": sum(
                    r["triggered"] for r in records if r["modes"][m]
                ),
                "hint_hit": sum(
                    bool(h & set(r["hints"]))
                    for r in records if r["modes"][m]
                ),
            }
            for m, h in MODE_TO_HINTS.items()
        },
        "latency_s": {
            "total": {
                "median": round(float(np.median(totals)), 3),
                "p95": round(float(np.percentile(totals, 95)), 3),
                "max": round(max(totals), 3),
            },
            "nodes": {
                k: {
                    "n": len(v),
                    "median": round(float(np.median(v)), 4),
                    "max": round(max(v), 4),
                }
                for k, v in node_t.items()
            },
        },
    }

    print(json.dumps(summary, indent=2))

    REPORTS_DIR.mkdir(exist_ok=True)

    (
        REPORTS_DIR / "phase8_pipeline_eval.json"
    ).write_text(
        json.dumps(summary, indent=2)
    )

    if a.review:
        d = REPORTS_DIR / "review"
        d.mkdir(exist_ok=True)

        picks = (
            [
                i for i, r in enumerate(records)
                if r["label"] == 1
            ][:a.review]
            +
            [
                i for i, r in enumerate(records)
                if r["label"] == 0
            ][:a.review]
        )

        np.random.default_rng(RANDOM_SEED).shuffle(picks)

        key = []
        sheet = []

        for n, i in enumerate(picks, 1):
            name = f"review_{n:02d}.md"

            (
                d / name
            ).write_text(
                render_markdown(
                    InvestigationReport(**reports[i])
                ),
                encoding="utf-8",
            )

            key.append({
                "file": name,
                "true_label": records[i]["label"],
                "udi": int(sel.iloc[i]["udi"]),
            })

            sheet.append({
                "file": name,
                "claims_supported": "",
                "citations_relevant": "",
                "steps_cautious": "",
                "uncertainty_clear": "",
                "notes": "",
            })

        pd.DataFrame(sheet).to_csv(
            d / "review_sheet.csv", index=False
        )

        pd.DataFrame(key).to_csv(
            d / "review_key.csv", index=False
        )

        print(
            f"\nwrote {len(picks)} reports + review_sheet.csv "
            f"to {d}. Do NOT open review_key.csv until done."
        )


if __name__ == "__main__":
    main()
