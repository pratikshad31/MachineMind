
"""LangGraph workflow. Nodes are deterministic Python; routing uses computed values only.
validate_input -> predict -> detect_anomalies -> explain -> assess_risk
  -> [investigate_measurements -> retrieve_docs -> retrieve_similar]  (only if triggered)
  -> validate_evidence -> generate_report -> END"""
from __future__ import annotations

import time

from machinemind.agent.hints import HINTS, derive_hints
from machinemind.agent.report import excerpt, generate_investigation_report
from machinemind.agent.routing import is_triggered, next_step, plan_steps
from machinemind.agent.state import InvestigationState
from machinemind.ml.anomaly import feature_deviations
from machinemind.tools import (
    Resources, detect_anomalies, explain_prediction, predict_machine_failure,
    retrieve_maintenance_documents, retrieve_similar_cases, validate_evidence, validate_sensor_frame,
)
from machinemind.tools.validation import MACHINE_ID_RE

MAX_DOCS = 5


def _timed(name, fn):
    def wrapper(state):
        t0 = time.perf_counter()
        update = fn(state)
        return {
            **update,
            "timings": {
                **state.get("timings", {}),
                name: round(time.perf_counter() - t0, 4)
            },
            "trace": state.get("trace", []) + [name]
        }

    wrapper.__name__ = name
    return wrapper


def _done(state, name):
    return [s for s in state.get("pending", []) if s != name]


def build_graph(res: Resources, llm=None):
    from langgraph.graph import END, START, StateGraph

    def validate_input(state):
        errors, mid = [], state.get("machine_id") or "unspecified"

        if not MACHINE_ID_RE.match(mid):
            errors.append(
                "machine_id must be 1-64 characters: letters, digits, space, _ . -"
            )

        v = validate_sensor_frame(state["raw_df"])
        errors += v.errors
        ri = state.get("row_index")

        if v.ok and ri is not None and not 0 <= ri < len(v.clean):
            errors.append(
                f"row_index {ri} is out of range (0..{len(v.clean) - 1})."
            )

        if errors:
            return {
                "status": "invalid_input",
                "validation_errors": errors,
                "validation_warnings": v.warnings
            }

        return {
            "status": "ok",
            "df": v.clean,
            "machine_id": mid,
            "validation_errors": [],
            "validation_warnings": v.warnings
        }

    def predict(state):
        preds = predict_machine_failure(state["df"], res)
        ri = state.get("row_index")

        fi = (
            int(ri)
            if ri is not None
            else int(preds["risk_probability"].to_numpy().argmax())
        )

        row = preds.iloc[fi]

        return {
            "predictions": preds,
            "focus_index": fi,
            "prediction": {
                "risk_probability": float(row.risk_probability),
                "above_threshold": bool(row.above_threshold),
                "risk_category": str(row.risk_category)
            }
        }

    def detect(state):
        an = detect_anomalies(state["df"], res)
        r = an.iloc[state["focus_index"]]

        return {
            "anomalies": an,
            "anomaly": {
                "score": float(r.anomaly_score),
                "flagged": bool(r.is_anomaly),
                "threshold": float(res.anomaly["threshold"])
            }
        }

    def explain(state):
        return {
            "explanation": explain_prediction(
                state["df"].iloc[[state["focus_index"]]], res
            )
        }

    def assess_risk(state):
        p, a = state["prediction"], state["anomaly"]

        trig = is_triggered(
            p["above_threshold"],
            p["risk_category"],
            a["flagged"]
        )

        hints = (
            derive_hints([], state["explanation"].get("items", []))
            if trig else []
        )

        return {
            "risk": {"triggered": trig, "hints": hints},
            "pending": plan_steps(trig)
        }

    def investigate(state):
        devs = feature_deviations(
            state["df"].iloc[[state["focus_index"]]], res.ref_stats
        )[0]

        devs = sorted(
            devs,
            key=lambda d: -abs(d["robust_z"])
        )

        hints = derive_hints(
            devs, state["explanation"].get("items", [])
        )

        return {
            "deviations": devs,
            "risk": {**state["risk"], "hints": hints},
            "pending": _done(state, "investigate_measurements")
        }

    def retrieve_docs(state):
        hints = state["risk"]["hints"] or ["general_review"]

        upd = {
            "risk": {**state["risk"], "hints": hints},
            "pending": _done(state, "retrieve_docs")
        }

        try:
            per_hint, best = {}, {}

            for h in hints:
                r = retrieve_maintenance_documents(
                    HINTS[h]["query"],
                    state["machine_type"],
                    res,
                    k=3
                )

                per_hint[h] = [x.chunk_id for x in r.hits]

                for x in r.hits:
                    if (
                        x.chunk_id not in best
                        or x.similarity > best[x.chunk_id].similarity
                    ):
                        best[x.chunk_id] = x

            ranked = sorted(
                best.values(),
                key=lambda x: -x.similarity
            )[:MAX_DOCS]

            ref_of = {
                x.chunk_id: f"D{i}"
                for i, x in enumerate(ranked, 1)
            }

            docs = [
                {
                    "ref": ref_of[x.chunk_id],
                    "chunk_id": x.chunk_id,
                    "doc_id": x.citation["doc_id"],
                    "title": x.citation["title"],
                    "section": x.citation.get("section", ""),
                    "page": x.citation.get("page", 0),
                    "doc_type": x.citation.get("doc_type", ""),
                    "similarity": x.similarity,
                    "citation_text": x.citation_text,
                    "excerpt": excerpt(
                        x.text,
                        x.citation.get("section", "")
                    )
                }
                for x in ranked
            ]

            by_hint = {
                h: [ref_of[c] for c in cs if c in ref_of]
                for h, cs in per_hint.items()
            }

            return {
                **upd,
                "docs": docs,
                "docs_by_hint": by_hint,
                "retrieval_error": None
            }

        except Exception as exc:
            return {
                **upd,
                "docs": [],
                "docs_by_hint": {h: [] for h in hints},
                "retrieval_error": f"{type(exc).__name__}: {exc}"
            }

    def retrieve_similar(state):
        try:
            sim = retrieve_similar_cases(
                state["df"].iloc[[state["focus_index"]]], res
            )
        except Exception as exc:
            sim = {
                "available": False,
                "error": f"{type(exc).__name__}: {exc}"
            }

        return {
            "similar": sim,
            "pending": _done(state, "retrieve_similar")
        }

    def validate_ev(state):
        p, a = state["prediction"], state["anomaly"]

        return {
            "evidence_check": validate_evidence(
                triggered=state["risk"]["triggered"],
                above_threshold=p["above_threshold"],
                anomaly_flagged=a["flagged"],
                deviations=state.get("deviations", []),
                explanation=state["explanation"],
                docs=state.get("docs", []),
                hints=state["risk"]["hints"],
                docs_by_hint=state.get("docs_by_hint", {}),
                similar=state.get("similar", {}),
                retrieval_error=state.get("retrieval_error")
            )
        }

    def generate_report(state):
        preds = state["predictions"]
        an = state["anomalies"]
        meta = res.meta
        vm = meta.get("validation_metrics", {})

        data = {
            "machine_id": state["machine_id"],
            "machine_type": state["machine_type"],
            "n_readings": len(state["df"]),
            "focus_index": state["focus_index"],
            "batch": {
                "n_above": int(preds["above_threshold"].sum()),
                "n_anomalies": int(an["is_anomaly"].sum()),
                "max_score": float(preds["risk_probability"].max())
            },
            "prediction": state["prediction"],
            "meta": {
                "threshold": meta["threshold"],
                "calibration": meta["calibration"],
                "model": meta["model"],
                "validation_recall": float(
                    vm.get("recall", float("nan"))
                ),
                "validation_precision": float(
                    vm.get("precision", float("nan"))
                )
            },
            "anomaly": state["anomaly"],
            "deviations": state.get("deviations", []),
            "explanation": state["explanation"],
            "hints": state["risk"]["hints"],
            "triggered": state["risk"]["triggered"],
            "docs": state.get("docs", []),
            "docs_by_hint": state.get("docs_by_hint", {}),
            "similar": state.get("similar", {}),
            "evidence_check": state["evidence_check"]
        }

        client = llm if state.get("use_llm") else None

        return {
            "report": generate_investigation_report(
                data, llm=client
            ).model_dump()
        }

    g = StateGraph(InvestigationState)

    nodes = {
        "validate_input": validate_input,
        "predict": predict,
        "detect_anomalies": detect,
        "explain": explain,
        "assess_risk": assess_risk,
        "investigate_measurements": investigate,
        "retrieve_docs": retrieve_docs,
        "retrieve_similar": retrieve_similar,
        "validate_evidence": validate_ev,
        "generate_report": generate_report
    }

    for name, fn in nodes.items():
        g.add_node(name, _timed(name, fn))

    g.add_edge(START, "validate_input")

    g.add_conditional_edges(
        "validate_input",
        lambda s: "predict" if s["status"] == "ok" else "stop",
        {"predict": "predict", "stop": END}
    )

    g.add_edge("predict", "detect_anomalies")
    g.add_edge("detect_anomalies", "explain")
    g.add_edge("explain", "assess_risk")

    step_map = {
        "investigate_measurements": "investigate_measurements",
        "retrieve_docs": "retrieve_docs",
        "retrieve_similar": "retrieve_similar",
        "validate_evidence": "validate_evidence"
    }

    for src in (
        "assess_risk",
        "investigate_measurements",
        "retrieve_docs",
        "retrieve_similar"
    ):
        g.add_conditional_edges(
            src,
            lambda s: next_step(s.get("pending", [])),
            step_map
        )

    g.add_edge("validate_evidence", "generate_report")
    g.add_edge("generate_report", END)

    return g.compile()
