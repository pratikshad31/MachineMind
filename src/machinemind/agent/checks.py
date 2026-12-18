
"""Automated report rubric. Part 1 of report evaluation; the manual review is part 2."""
from __future__ import annotations

import re

from machinemind.agent.narrative import FORBIDDEN
from machinemind.config import DOCUMENTS_DIR

REQUIRED_KEYS = [
    "machine", "summary", "prediction", "anomaly", "explanation",
    "possible_causes", "similar_observations", "inspection_steps",
    "sources", "uncertainty", "evidence", "generation"
]


def known_doc_ids() -> set[str]:
    """Document IDs recorded in documents/SOURCES.md."""
    text = (DOCUMENTS_DIR / "SOURCES.md").read_text(encoding="utf-8")
    ids = set(re.findall(r"^\|\s*([A-Za-z0-9_-]+)\s*\|", text, flags=re.M))
    return {i for i in ids if i.strip("-") and i != "doc_id"}


def check_report(rep: dict, known_ids: set[str] | None = None) -> list[str]:
    """Returns a list of problems (empty = passes). Checks integrity, not sensibleness."""
    missing = [k for k in REQUIRED_KEYS if k not in rep]
    if missing:
        return [f"missing sections: {missing}"]

    problems: list[str] = []
    ev_ids = {e["id"] for e in rep["evidence"]}
    src_refs = {s["ref"] for s in rep["sources"]}
    unc = rep["uncertainty"]

    if not 0.0 <= rep["prediction"]["risk_score"] <= 1.0:
        problems.append("risk_score outside [0, 1]")

    for c in rep["possible_causes"]:
        bad = [i for i in c["evidence_ids"] if i not in ev_ids]
        if bad:
            problems.append(f"cause '{c['hint']}' cites unknown evidence ids {bad}")

    for s in rep["inspection_steps"]:
        bad = [r for r in s["supported_by"] if r not in src_refs]
        if bad:
            problems.append(f"step cites unknown source refs {bad}")
        if not s["supported_by"] and not s["text"].startswith("General suggestion"):
            problems.append(
                "an unsupported inspection step is not labelled as a general suggestion"
            )

    for s in rep["sources"]:
        citation = s["citation"]

        if not re.search(
            r"\bpage\s+(?:not available|[1-9]\d*)\b",
            citation,
            flags=re.I,
        ):
            problems.append(
                f"citation for {s['ref']} has no valid page statement"
            )

        if known_ids is not None and not any(
            re.search(
                rf"\(doc\s+{re.escape(doc_id)}\s*,",
                citation,
                flags=re.I,
            )
            for doc_id in known_ids
        ):
            problems.append(
                f"citation for {s['ref']} does not match a document in SOURCES.md"
            )

    texts = (
        [rep["summary"]]
        + [c["explanation"] for c in rep["possible_causes"]]
        + [s["text"] for s in rep["inspection_steps"]]
    )

    for t in texts:
        for pat in FORBIDDEN:
            if re.search(pat, t, flags=re.I):
                problems.append(f"forbidden wording ({pat}) in: {t[:60]}...")

    stm = " ".join(unc.get("statements", [])).lower()

    if "authorise" not in stm:
        problems.append("missing the 'does not authorise repairs' statement")

    if "synthetic" not in stm:
        problems.append("missing the synthetic-data statement")

    if unc["evidence_level"] == "none_triggered":
        if rep["possible_causes"] or rep["inspection_steps"]:
            problems.append(
                "causes or steps present although no investigation was triggered"
            )
    elif not rep["possible_causes"] or not rep["inspection_steps"]:
        problems.append("investigation triggered but causes or steps are missing")

    return problems
