
"""Compile MEASURED results into reports/EVALUATION.md.
Missing inputs are shown as 'not run yet'.
"""
import json

import pandas as pd

from machinemind.config import MODELS_DIR, REPORTS_DIR


def load(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def f(x, nd=3):
    return "n/a" if x is None else (
        f"{x:.{nd}f}" if isinstance(x, float) else str(x)
    )


def table(headers, rows):
    out = [
        "| " + " | ".join(headers) + " |",
        "|" + "---|" * len(headers)
    ]
    return out + [
        "| " + " | ".join(str(c) for c in r) + " |"
        for r in rows
    ]


def main() -> None:
    L = [
        "# Evaluation results",
        "",
        "All numbers below were measured by the scripts in this repository. "
        "Data is synthetic (AI4I 2020, CC BY 4.0), so none of this "
        "demonstrates real-world industrial performance. Sections marked "
        "'not run yet' have no measurement.",
        ""
    ]

    split = load(REPORTS_DIR / "phase2_split.json")
    L += ["## 1. Data split", ""]

    L += table(
        ["split", "rows", "failures", "failure rate"],
        [
            [k, v["rows"], v["failures"], f(v["failure_rate"], 4)]
            for k, v in split["splits"].items()
        ]
    ) if split else ["Not run yet."]

    comp = load(REPORTS_DIR / "phase3_comparison.json")
    meta = load(MODELS_DIR / "failure_model_meta.json")

    L += [
        "",
        "## 2. Model comparison (5-fold CV on the training split)",
        ""
    ]

    if comp:
        rows = sorted(
            comp["results"],
            key=lambda r: -r["pr_auc"]
        )

        L += table(
            [
                "config", "PR-AUC (mean ± std)", "ROC-AUC",
                "precision@0.5", "recall@0.5", "train-CV gap"
            ],
            [
                [
                    r["name"],
                    f"{f(r['pr_auc'])} ± {f(r['pr_auc_std'])}",
                    f(r["roc_auc"]),
                    f(r["precision@0.5"]),
                    f(r["recall@0.5"]),
                    f(r["gap"])
                ]
                for r in rows
            ]
        )

        L += [
            "",
            "Ablation (engineered minus base features, PR-AUC):",
            ""
        ]

        for m in sorted({
            r["model"] for r in comp["results"]
        }):
            e = [
                r for r in comp["results"]
                if r["model"] == m
                and r["engineered"]
                and not r["smote"]
            ]
            b = [
                r for r in comp["results"]
                if r["model"] == m
                and not r["engineered"]
                and not r["smote"]
            ]

            if e and b:
                L.append(
                    f"- {m}: {e[0]['pr_auc'] - b[0]['pr_auc']:+.3f}"
                )

        L += [
            "",
            f"Selected: `{comp['selected']['name']}` "
            "(rule: simplest model within one std of the best PR-AUC)."
        ]
    else:
        L.append("Not run yet.")

    L += [
        "",
        "## 3. Chosen model: validation and one-time test evaluation",
        ""
    ]

    if meta:
        vm = meta["validation_metrics"]

        L += [
            f"- Model: {meta['model']}; calibration adopted: "
            f"{meta['calibration']}",
            f"- Threshold {f(meta['threshold'], 4)} "
            f"({meta['threshold_rule']})",
            f"- Validation: PR-AUC {f(vm['pr_auc'])}, "
            f"precision {f(vm['precision'])}, "
            f"recall {f(vm['recall'])}, F1 {f(vm['f1'])}, "
            f"FN {vm['fn']} "
            f"(train PR-AUC {f(meta['train_pr_auc'])})"
        ]

    test = load(REPORTS_DIR / "phase3_test_eval.json")

    if test:
        m, ci = test["metrics"], test["bootstrap_95ci"]

        L += ["", "Test set (evaluated once):", ""]

        L += table(
            ["metric", "value", "95% bootstrap CI"],
            [
                [
                    k, f(m[k]),
                    f"{f(ci[k][0])} to {f(ci[k][1])}"
                ]
                for k in ("pr_auc", "precision", "recall")
            ]
        )

        L += [
            "",
            f"Confusion counts: TP {m['tp']}, FP {m['fp']}, "
            f"FN {m['fn']}, TN {m['tn']}. "
            "With so few positives the intervals are wide; "
            "very high scores are expected on rule-generated synthetic labels."
        ]
    else:
        L += ["", "Test evaluation: not run yet."]

    an = load(REPORTS_DIR / "phase3_anomaly.json")

    L += [
        "",
        "## 4. Anomaly detection (Isolation Forest, validation)",
        ""
    ]

    L += [
        f"- Flagged {an['flagged_total']} rows "
        f"({f(an['flag_rate_val_observed'])} of validation); "
        f"{an['failures_flagged']} of {an['failures_total']} failures flagged",
        f"- Anomaly score vs failure label: "
        f"PR-AUC {f(an['score_vs_failure_pr_auc'])}, "
        f"ROC-AUC {f(an['score_vs_failure_roc_auc'])} "
        "(unsupervised: modest ranking is expected)"
    ] if an else ["Not run yet."]

    rag = load(REPORTS_DIR / "phase4_retrieval_eval.json")

    L += ["", "## 5. Retrieval", ""]



    pe = load(REPORTS_DIR / "phase8_pipeline_eval.json")
    if rag:
        L += [
            f"{rag['answerable_question_count']} answerable and "
            f"{rag['out_of_scope_question_count']} out-of-scope questions "
            f"({rag['evaluation_question_count']} total; top-k={rag['top_k']}). "
            "Questions and corpus were written by the project author, "
            "which may flatter the scores.",
            ""
        ]

        L += table(
            ["metric", "value"],
            [
                ["Precision@5", f(rag["precision_at_5"])],
                ["Recall@5", f(rag["recall_at_5"])],
                ["MRR", f(rag["mrr"])],
                ["Configured similarity threshold",
                 f(rag["configured_threshold"])],
            ]
        )

        L += ["", "Threshold sensitivity:", ""]

        L += table(
            ["threshold", "answerable acceptance", "out-of-scope rejection"],
            [
                [
                    f(item["threshold"]),
                    f(item["answerable_acceptance_rate"]),
                    f(item["oos_rejection_rate"]),
                ]
                for item in rag["threshold_sweep"]
            ]
        )

        below_three = sum(
            1
            for item in rag["question_results"]
            if not item["is_oos"]
            and item["reciprocal_rank"] > 0
            and item["reciprocal_rank"] < 1 / 3
        )

        L += [
            "",
            f"Answerable questions whose first relevant document "
            f"ranked below 3: {below_three}"
        ]
    else:
        L.append("Not run yet.")
    L += [
        "",
        "## 6. Whole pipeline (validation rows, template reports)",
        ""
    ]

    if pe:
        c, inv = pe["config"], pe["investigated"]

        L += [
            f"- {c['n_failures']} failures + "
            f"{c['n_non_failures']} sampled non-failures; {c['split']}",
            f"- Routing violations: {pe['routing_violations']}; "
            f"automated report-check failures: "
            f"{pe['report_check_failures']} "
            f"{pe['report_check_examples'] or ''}",
            f"- Investigations triggered for failures: "
            f"{inv['failures']['k']}/{inv['failures']['n']} "
            f"(95% CI {inv['failures']['wilson95']})",
            f"- Investigations triggered for non-failures: "
            f"{inv['non_failures']['k']}/{inv['non_failures']['n']} "
            f"(95% CI {inv['non_failures']['wilson95']})",
            f"- Evidence levels, failures: "
            f"{pe['evidence_levels']['failures']}; "
            f"non-failures: {pe['evidence_levels']['non_failures']}",
            f"- Retrieval unavailable: {pe['retrieval_unavailable']}; "
            f"SHAP unavailable: {pe['explanations_unavailable']}; "
            f"triggered but no sources: {pe['triggered_without_sources']}",
            f"- Cold start: resources {pe['resources_load_s']} s, "
            f"first investigation {pe['cold_start_investigation_s']} s",
            f"- Latency per investigation (s): "
            f"{pe['latency_s']['total']}",
            "",
            "Did the report point at the mechanism matching the labelled "
            "failure mode? (mapping is the author's assumption; RNF "
            "excluded as random)",
            ""
        ]

        L += table(
            ["mode", "rows", "investigated", "matching hint present"],
            [
                [
                    m.upper(), v["n"],
                    v["investigated"], v["hint_hit"]
                ]
                for m, v in pe["hint_alignment"].items()
            ]
        )
    else:
        L.append("Not run yet.")

    rv = REPORTS_DIR / "review" / "review_sheet.csv"

    L += ["", "## 7. Manual report review (blind)", ""]

    if rv.exists():
        df = pd.read_csv(rv)

        cols = [
            "claims_supported",
            "citations_relevant",
            "steps_cautious",
            "uncertainty_clear"
        ]

        if df[cols].isna().all().all():
            L.append("Review sheet exists but has not been filled in.")
        else:
            L += table(
                ["criterion", "yes", "no", "blank"],
                [
                    [
                        c,
                        int((df[c].astype(str).str.upper() == "Y").sum()),
                        int((df[c].astype(str).str.upper() == "N").sum()),
                        int(df[c].isna().sum())
                    ]
                    for c in cols
                ]
            )

            L.append(
                f"\n{len(df)} reports reviewed by the project author."
            )
    else:
        L.append("Not run yet.")

    e2e = load(REPORTS_DIR / "phase8_e2e_latency.json")

    L += [
        "",
        "## 8. API latency and robustness (loopback, single machine)",
        ""
    ]

    if e2e:
        L += [
            f"{e2e['rows_per_upload']} rows per upload; "
            f"first observed run (not confirmed cold): "
            f"{e2e['first_run_s'].get('investigation_total')} "
            "s total investigation.",
            ""
        ]

        L += table(
            ["step", "n", "min s", "median s", "max s"],
            [
                [
                    k, v["n"], v["min"],
                    v["median"], v["max"]
                ]
                for k, v in e2e["steady_state_s"].items()
            ]
        )

        inj = e2e["injection"]

        L += [
            "",
            f"Failure injection over HTTP: "
            f"{sum(i['pass'] for i in inj)}/{len(inj)} "
            "cases returned the expected status."
        ]
    if "concurrency" in e2e:
            cc = e2e["concurrency"]
            submission = cc["submission_to_started_s"]

            L.append(
                f"Concurrency: {cc['accepted']}/{cc['submitted']} "
                f"investigations accepted; "
                f"lifecycle timestamp intervals overlapping: "
                f"{cc['lifecycle_interval_overlaps']}; "
                f"submission-to-started time (s): {submission}; "
                f"wall time: {cc['wall_s']} s. "
                "Lifecycle overlap does not imply simultaneous pipeline "
                "execution; the integration test verifies serialized execution."
            )


    if "llm" in e2e:
        L.append(f"Local LLM runs: {e2e['llm']}")
    else:
        L.append("Optional local LLM evaluation: not run.")

    L += [
        "",
        "## Limitations of this evaluation",
        "",
        "- Synthetic data with rule-generated labels; scores do not transfer to real machines.",
        "- Threshold and agent alert rates were tuned or measured on the validation split: optimistic.",
        "- Small positive counts: read the intervals, not the point values.",
        "- The retrieval set and manual review were produced by a single author.",
        "- Latency was measured on one CPU-only laptop over loopback."
    ]

    out = REPORTS_DIR / "EVALUATION.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")

    print("\n".join(L))
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
