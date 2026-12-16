
"""Usage:
  python scripts/run_investigation.py
  python scripts/run_investigation.py --llm
  python scripts/run_investigation.py --csv my.csv --row 5 --machine-id LINE-3
"""
import argparse
import json
import time

import pandas as pd

from machinemind.agent.report import InvestigationReport, render_markdown
from machinemind.agent.run import run_investigation
from machinemind.config import RANDOM_SEED, REPORTS_DIR
from machinemind.ml.split import load_split
from machinemind.tools import Resources


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--row", type=int)
    ap.add_argument("--machine-id", default="DEMO-1")
    ap.add_argument("--llm", action="store_true")
    a = ap.parse_args()

    df = (
        pd.read_csv(a.csv)
        if a.csv
        else load_split("val").sample(
            a.n, random_state=RANDOM_SEED
        )
    )

    t0 = time.perf_counter()
    res = Resources()
    print(
        f"resources loaded in {time.perf_counter() - t0:.1f}s",
        res.warnings or ""
    )

    out = run_investigation(
        df.reset_index(drop=True),
        res,
        machine_id=a.machine_id,
        row_index=a.row,
        use_llm=a.llm
    )

    if out["status"] != "ok":
        print("INVALID INPUT:", *out["errors"], sep="\n  - ")
        return

    print("path taken:", " -> ".join(out["trace"]))
    print("timings (s):", out["timings"])
    print("generation:", out["report"]["generation"], "\n")

    print(
        render_markdown(
            InvestigationReport(**out["report"])
        )
    )

    REPORTS_DIR.mkdir(exist_ok=True)

    (
        REPORTS_DIR / "phase5_sample_report.json"
    ).write_text(
        json.dumps(out["report"], indent=2, default=str)
    )


if __name__ == "__main__":
    main()
