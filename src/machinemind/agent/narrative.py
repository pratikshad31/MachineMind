
"""LLM narrative: compact evidence in, validated JSON out."""
from __future__ import annotations

import json
import re

from pydantic import BaseModel, Field, ValidationError

from machinemind.agent.hints import HINTS
from machinemind.agent.llm import LLMError

SYSTEM = (
    "You write short neutral text for a maintenance decision-support tool. "
    "You receive evidence items, each with an id. Rules: use ONLY information "
    "in the evidence items; do not introduce any number that is not in the "
    "evidence; never say a machine will fail or is faulty; never give repair "
    "instructions; refer to evidence by id in evidence_ids. Reply with JSON only, "
    "shaped as "
    '{"summary": "2-3 sentences", "cause_notes": '
    '[{"hint": "<one of the listed hint keys>", '
    '"explanation": "1-2 sentences", "evidence_ids": ["R1"]}]} '
    "with one note per listed hint."
)

FORBIDDEN = [
    r"\bwill\s+(?:definitely\s+|certainly\s+)?fail\b",
    r"\b(?:definitely|certainly|guaranteed?|undoubtedly)\b",
    r"\b(?:is|are)\s+(?:faulty|broken|defective)\b",
    r"\b(?:replace|repair|tighten|disassemble|bypass|override|restart|shut\s*down)\b",
]

NUM = re.compile(r"\d+(?:\.\d+)?")
ID = re.compile(r"\b[A-Z]\d+\b")


class CauseNote(BaseModel):
    hint: str
    explanation: str = Field(min_length=10, max_length=450)
    evidence_ids: list[str] = Field(min_length=1, max_length=6)


class Narrative(BaseModel):
    summary: str = Field(min_length=20, max_length=700)
    cause_notes: list[CauseNote] = Field(default_factory=list, max_length=3)


def build_pack(evidence, hints: list[str]) -> dict:
    return {
        "hints": {h: HINTS[h]["title"] for h in hints},
        "evidence": [
            {"id": e.id, "text": e.text}
            for e in evidence
        ]
    }


def _numbers(text: str) -> set[str]:
    return set(NUM.findall(ID.sub(" ", text)))


def check_narrative(
    n: Narrative,
    evidence,
    hints: list[str]
) -> list[str]:

    ids = {e.id for e in evidence}

    allowed = (
        set().union(*[_numbers(e.text) for e in evidence])
        if evidence else set()
    )

    problems = []
    texts = [n.summary] + [
        c.explanation for c in n.cause_notes
    ]

    for c in n.cause_notes:
        if c.hint not in hints:
            problems.append(f"unknown hint '{c.hint}'")

        bad = [
            i for i in c.evidence_ids
            if i not in ids
        ]

        if bad:
            problems.append(f"unknown evidence ids {bad}")

    for t in texts:
        extra = _numbers(t) - allowed

        if extra:
            problems.append(
                f"numbers not in evidence: {sorted(extra)}"
            )

        for pat in FORBIDDEN:
            if re.search(pat, t, flags=re.I):
                problems.append(
                    f"forbidden wording matched: {pat}"
                )

    return problems


def generate_narrative(
    pack: dict,
    evidence,
    llm,
    max_attempts: int = 2
):
    """Returns a validated narrative or None, with usage statistics."""

    stats = {
        "attempts": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "llm_seconds": 0.0,
        "error": None
    }

    hints = list(pack["hints"])

    messages = [
        {"role": "system", "content": SYSTEM},
        {
            "role": "user",
            "content": json.dumps(pack, ensure_ascii=False)
        }
    ]

    problems: list[str] = []

    for _ in range(max_attempts):
        stats["attempts"] += 1

        try:
            content, s = llm.chat_json(messages)

        except LLMError as exc:
            stats["error"] = f"llm_error: {exc}"
            return None, stats

        stats["prompt_tokens"] += s.get("prompt_tokens", 0)
        stats["completion_tokens"] += s.get("completion_tokens", 0)
        stats["llm_seconds"] += s.get("seconds", 0.0)

        try:
            narrative = Narrative.model_validate_json(content)
            problems = check_narrative(
                narrative,
                evidence,
                hints
            )

        except (ValidationError, ValueError) as exc:
            narrative = None
            problems = [str(exc)[:200]]

        if narrative is not None and not problems:
            stats["llm_seconds"] = round(
                stats["llm_seconds"], 2
            )
            return narrative, stats

        messages = messages + [
            {"role": "assistant", "content": content},
            {
                "role": "user",
                "content": (
                    "Rejected: "
                    + "; ".join(problems)[:400]
                    + ". Return corrected JSON only, following the rules."
                )
            }
        ]

    stats["llm_seconds"] = round(
        stats["llm_seconds"], 2
    )

    stats["error"] = (
        "validation_failed: "
        + "; ".join(problems)[:300]
    )

    return None, stats


def apply_narrative(report, narrative: Narrative) -> None:
    """Replace only summary and cause explanations."""

    report.summary = narrative.summary

    by_hint = {
        c.hint: c
        for c in report.possible_causes
    }

    for note in narrative.cause_notes:
        c = by_hint.get(note.hint)

        if c:
            c.explanation = note.explanation

            c.evidence_ids = (
                c.evidence_ids
                + [
                    i for i in note.evidence_ids
                    if i not in c.evidence_ids
                ]
            )
