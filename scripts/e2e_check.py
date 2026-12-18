
"""End-to-end check against a RUNNING API: per-step latency, serialisation under concurrency,
failure injection over HTTP. Uploads stay in the database (no cleanup endpoint exists).
Usage: python scripts/e2e_check.py --repeat 5 --rows 300 --concurrent 3 [--llm-runs 2]"""
import argparse
import json
import os
import statistics
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import httpx
from dotenv import dotenv_values

from machinemind.config import RANDOM_SEED, REPORTS_DIR
from machinemind.ml.split import load_split

ROOT = Path(__file__).resolve().parents[1]
ENV = {**dotenv_values(ROOT / ".env"), **os.environ}
BASE, KEY = ENV.get("API_URL") or "http://127.0.0.1:8000", ENV.get("API_KEY", "")
MAX_MB = int(ENV.get("MAX_UPLOAD_MB") or 5)


def call(c, method, path, key=True, **kw):
    """key: True = configured key, False = no header, str = that exact key."""
    headers = {"X-API-Key": KEY} if key is True else ({"X-API-Key": key} if key else {})
    t0 = time.perf_counter()
    r = c.request(method, path, headers=headers, **kw)
    return r, time.perf_counter() - t0


def ts(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def summ(xs: list) -> dict:
    xs = sorted(xs)
    return {"n": len(xs), "min": round(xs[0], 3), "median": round(statistics.median(xs), 3),
            "max": round(xs[-1], 3)}


def sample_csv(n: int) -> bytes:
    # validation rows INCLUDING label and flag columns: the API must drop them
    return load_split("val").sample(n, random_state=RANDOM_SEED).to_csv(index=False).encode()


def wait_for(c, inv_id: str, timeout: float) -> dict:
    end = time.time() + timeout
    while time.time() < end:
        inv = call(c, "GET", f"/investigations/{inv_id}")[0].json()
        if inv["status"] in ("succeeded", "failed"):
            return inv
        time.sleep(0.2)
    raise TimeoutError(f"investigation {inv_id} did not finish in {timeout}s")


def upload(c, data: bytes):
    r, t = call(c, "POST", "/uploads", files={"file": ("e2e.csv", data, "text/csv")},
                data={"machine_id": "E2E-TEST"})
    r.raise_for_status()
    return r.json(), t


def one_run(c, data: bytes, use_llm: bool = False, timeout: float = 300) -> dict:
    steps = {}
    up, steps["upload"] = upload(c, data)
    for name in ("predictions", "anomalies"):
        r, steps[name] = call(c, "GET", f"/uploads/{up['id']}/{name}")
        r.raise_for_status()
    r, steps["analysis"] = call(c, "POST", f"/uploads/{up['id']}/analysis")
    r.raise_for_status()
    t0 = time.perf_counter()
    r, steps["investigation_submit"] = call(
        c, "POST", "/investigations",
        json={"upload_id": up["id"], "use_llm": use_llm}
    )
    r.raise_for_status()
    inv = wait_for(c, r.json()["id"], timeout)
    steps["investigation_total"] = time.perf_counter() - t0
    if inv["status"] != "succeeded":
        raise RuntimeError(f"investigation failed: {inv['error']}")
    r, steps["report_fetch"] = call(c, "GET", f"/reports/{inv['report_id']}")
    gen = r.json()["report"]["generation"]
    _, steps["markdown_fetch"] = call(c, "GET", f"/reports/{inv['report_id']}/markdown")
    return {
        "steps": steps,
        "submission_to_started_s": (
    ts(inv["started_at"]) - ts(inv["created_at"])
).total_seconds(),
"lifecycle_duration_s": (
    ts(inv["finished_at"]) - ts(inv["started_at"])
).total_seconds(),
        "mode": gen["mode"], "fallback": gen["fallback_reason"],
        "tokens": gen["prompt_tokens"] + gen["completion_tokens"]
    }


def concurrency(c, data: bytes, k: int) -> dict:
    up, _ = upload(c, data)
    t0 = time.perf_counter()
    with ThreadPoolExecutor(k) as ex:
        resp = list(ex.map(
            lambda _: call(c, "POST", "/investigations",
                           json={"upload_id": up["id"]})[0], range(k)
        ))
    accepted = [r.json()["id"] for r in resp if r.status_code == 202]
    invs = [wait_for(c, i, 300) for i in accepted]
    wall = time.perf_counter() - t0
    iv = sorted((ts(i["started_at"]), ts(i["finished_at"])) for i in invs)
    overlaps = sum(iv[j + 1][0] < iv[j][1] for j in range(len(iv) - 1))
    return {
        "submitted": k, "accepted": len(accepted),
        "rejected_429": sum(r.status_code == 429 for r in resp),
        "all_succeeded": all(i["status"] == "succeeded" for i in invs),
        "lifecycle_interval_overlaps": overlaps,
"submission_to_started_s": summ([
    (ts(i["started_at"]) - ts(i["created_at"])).total_seconds()
    for i in invs
]),
        "wall_s": round(wall, 2)
    }


def injection(c, valid: bytes, upload_id: str) -> list:
    big = b"a,b\n" + b"1,2\n" * ((MAX_MB + 1) * 1024 * 1024 // 4)
    f = lambda name, data: {"file": (name, data, "text/csv")}  # noqa: E731
    cases = [
        ("no API key", "GET", "/machines", False, {}, 401),
        ("wrong API key", "GET", "/machines", "wrong-key-wrong-key-123", {}, 401),
        ("non-csv extension", "POST", "/uploads", True, {"files": f("x.txt", valid)}, 415),
        ("missing column", "POST", "/uploads", True,
         {"files": f("x.csv", b"type,air_temp_k\nL,300\n")}, 422),
        ("binary content", "POST", "/uploads", True,
         {"files": f("x.csv", b"type\n\x00\x01\x02")}, 422),
        (f"oversize (> {MAX_MB} MB)", "POST", "/uploads", True,
         {"files": f("x.csv", big)}, 413),
        ("machine_id injection", "POST", "/uploads", True,
         {"files": f("x.csv", valid),
          "data": {"machine_id": "x'; DROP TABLE machines;--"}}, 422),
        ("unknown upload id", "POST", "/investigations", True,
         {"json": {"upload_id": "0" * 32}}, 404),
        ("malformed upload id", "POST", "/investigations", True,
         {"json": {"upload_id": "abc"}}, 422),
        ("row_index out of range", "POST", "/investigations", True,
         {"json": {"upload_id": upload_id, "row_index": 10 ** 6}}, 422),
        ("unknown report id", "GET", f"/reports/{'0' * 32}", True, {}, 404),
        ("history filter injection", "GET", "/investigations", True,
         {"params": {"machine_id": "x' OR '1'='1"}}, 422)
    ]
    out = []
    for name, method, path, key, kw, expected in cases:
        try:
            status = call(c, method, path, key, **kw)[0].status_code
        except httpx.HTTPError as exc:
            status = f"transport error: {type(exc).__name__}"
        out.append({
            "case": name, "expected": expected,
            "got": status, "pass": status == expected
        })
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--rows", type=int, default=300)
    ap.add_argument("--concurrent", type=int, default=3)
    ap.add_argument("--llm-runs", type=int, default=0)
    a = ap.parse_args()

    c = httpx.Client(base_url=BASE, timeout=180)
    try:
        health = c.get("/health").json()
    except httpx.HTTPError:
        print(f"API not reachable at {BASE}. Start it first.")
        return 2
    if health["status"] != "ok":
        print("API health is not ok:", health,
              "\nThis script needs the database AND model artefacts.")
        return 2

    data = sample_csv(a.rows)
    print(f"{a.repeat} template runs on {a.rows} rows each ...")
    runs = [one_run(c, data) for _ in range(a.repeat)]
    steady = runs[1:] if len(runs) > 1 else runs
    result = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "api_url": BASE,
        "rows_per_upload": a.rows,
        "first_run_s": {k: round(v, 3) for k, v in runs[0]["steps"].items()},
        "steady_state_s": {
            k: summ([r["steps"][k] for r in steady]) for k in runs[0]["steps"]
        },
	        "server_lifecycle_s": summ([
            r["lifecycle_duration_s"] for r in steady
        ]),
        "note": "first run is a cold start only if the API was not used since it started"
    }

    up, _ = upload(c, sample_csv(20))
    result["injection"] = injection(c, sample_csv(20), up["id"])
    if a.concurrent > 1:
        result["concurrency"] = concurrency(c, data, a.concurrent)
    if a.llm_runs:
        print(f"{a.llm_runs} LLM runs (slow on CPU) ...")
        lr = [one_run(c, data, use_llm=True, timeout=900) for _ in range(a.llm_runs)]
        result["llm"] = {
            "investigation_total_s": summ([
                r["steps"]["investigation_total"] for r in lr
            ]),
            "modes": dict(Counter(r["mode"] for r in lr)),
            "fallback_reasons": [r["fallback"] for r in lr if r["fallback"]],
            "tokens_per_run": [r["tokens"] for r in lr]
        }

    print(json.dumps(result, indent=2))
    failed = [i["case"] for i in result["injection"] if not i["pass"]]
    print("\nINJECTION: all passed" if not failed
          else f"\nINJECTION FAILURES: {failed}")
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "phase8_e2e_latency.json").write_text(
        json.dumps(result, indent=2)
    )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
