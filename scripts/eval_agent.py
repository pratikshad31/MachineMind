
"""Run single-row investigations on validation rows.
Usage: python scripts/eval_agent.py [--llm] [--n 8]
"""
import argparse
import json

import numpy as np
import pandas as pd

from machinemind.agent.run import run_investigation
from machinemind.config import RANDOM_SEED, REPORTS_DIR
from machinemind.data_io import TARGET
from machinemind.ml.split import load_split
from machinemind.tools import Resources


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", action="store_true")
    ap.add_argument("--n", type=int, default=8)
    a = ap.parse_args()

    val, res = load_split("val"), Resources()

    rows = [
        val[val[TARGET] == k].sample(
            a.n, random_state=RANDOM_SEED
        )
        for k in (1, 0)
    ]

    rows = pd.concat([
        rows[0].assign(_k=1),
        rows[1].assign(_k=0)
    ])

    records = []

    for _, r in rows.iterrows():
        one = (
            r.to_frame()
            .T.drop(columns=["_k"])
            .infer_objects()
        )

        out = run_investigation(
            one, res, use_llm=a.llm
        )

        rep = out["report"]

        records.append({
            "true_label": int(r["_k"]),
            "trace": out["trace"],
            "triggered": "retrieve_docs" in out["trace"],
            "level": rep["uncertainty"]["evidence_level"],
            "mode": rep["generation"]["mode"],
            "fallback": rep["generation"]["fallback_reason"],
            "total_s": round(sum(out["timings"].values()), 2),
            "tokens": (
                rep["generation"]["prompt_tokens"]
                + rep["generation"]["completion_tokens"]
            )
        })

    for k, name in ((1, "failures"), (0, "non-failures")):
        sub = [x for x in records if x["true_label"] == k]

        print(
            f"{name}: {len(sub)} rows, "
            f"investigation triggered in "
            f"{sum(x['triggered'] for x in sub)}"
        )

    print(
        "evidence levels:",
        {
            level: sum(x["level"] == level for x in records)
            for level in (
                "none_triggered",
                "insufficient",
                "limited",
                "supported"
            )
        }
    )

    print(
        f"latency per investigation: median "
        f"{np.median([x['total_s'] for x in records]):.2f}s, "
        f"max {max(x['total_s'] for x in records):.2f}s"
    )

    if a.llm:
        n_llm = sum(
            x["mode"] == "llm" for x in records
        )

        print(
            f"LLM narrative accepted: {n_llm}/{len(records)}; "
            "fallbacks:",
            [x["fallback"] for x in records if x["fallback"]][:5]
        )

    REPORTS_DIR.mkdir(exist_ok=True)

    (
        REPORTS_DIR / "phase5_agent_eval.json"
    ).write_text(
        json.dumps(records, indent=2)
    )


if __name__ == "__main__":
    main()
