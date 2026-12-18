
"""The eight tools: separate, testable functions. Core package: no FastAPI imports."""
from __future__ import annotations

import pandas as pd
import hashlib
from types import SimpleNamespace
from machinemind.data_io import MODE_FLAGS, TARGET
from machinemind.ml.anomaly import score_anomalies
from machinemind.ml.explain import explain_row
from machinemind.ml.predict import predict_risk
from machinemind.tools.resources import Resources


# 1. Predict machine failure
def predict_machine_failure(sensor_data: pd.DataFrame, res: Resources) -> pd.DataFrame:
    return predict_risk(sensor_data, res.model, res.meta)


# 2. Detect unusual sensor readings
def detect_anomalies(sensor_data: pd.DataFrame, res: Resources) -> pd.DataFrame:
    return score_anomalies(res.anomaly, sensor_data)


# 3. Explain the prediction using SHAP
def explain_prediction(sensor_row: pd.DataFrame, res: Resources, top_k: int = 3) -> dict:
    """Never raises: an explanation failure must not kill the investigation."""
    try:
        items = explain_row(
            res.explain_pipe,
            res.explainer,
            res.explain_names,
            sensor_row,
            top_k,
        )
        return {
            "available": True,
            "items": items,
            "explainer": type(res.explainer).__name__,
        }
    except Exception as exc:
        return {
            "available": False,
            "items": [],
            "error": f"{type(exc).__name__}: {exc}",
        }


# 4. Trend analysis (deferred)
def analyze_sensor_trends(sensor_data: pd.DataFrame) -> dict:
    return {
        "available": False,
        "reason": (
            "AI4I has no time dimension: each row is an independent observation, "
            "so no trend can be computed. Simulated trends are not presented as real."
        ),
    }


# 5. Retrieve maintenance documents
def retrieve_maintenance_documents(
    query: str,
    machine_type: str,
    res: Resources,
    k: int = 3,
):
    """Retrieve documents and adapt Phase 4 results for Phase 5."""

    result = res.retriever.retrieve(
        query,
        k=k,
        machine_type=machine_type
    )

    hits = []


    for item in result.get("results", []):
        metadata = item.get("metadata") or {}
        citation = item.get("citation") or {}

        document_text = item.get("text", "")

        doc_id = citation.get("doc_id", metadata.get("doc_id", ""))
        title = citation.get("title", metadata.get("title", ""))
        source = citation.get("source", metadata.get("source", ""))
        page = citation.get("page", metadata.get("page", 0))
        section = citation.get("section", metadata.get("section", ""))
        doc_type = citation.get("doc_type", metadata.get("doc_type", ""))

        chunk_id = (
            metadata.get("chunk_id")
            or metadata.get("id")
            or hashlib.sha1(
                document_text.encode("utf-8")
            ).hexdigest()[:12]
        )

        if page and int(page) > 0:
            page_text = f"page {page}"
        else:
            page_text = "page not available"

        citation_text = (
            f"{title} [{doc_type}] "
            f"(doc {doc_id}, version v), {page_text}. "
            f"Source: {source}. Section: {section}."
        )

        hits.append(
            SimpleNamespace(
                chunk_id=str(chunk_id),
                similarity=float(item.get("similarity", 0.0)),
                citation={
                    "doc_id": doc_id,
                    "title": title,
                    "source": source,
                    "page": page,
                    "section": section,
                    "doc_type": doc_type,
                },
                citation_text=citation_text,
                text=document_text,
            )
        )

    return SimpleNamespace(hits=hits)



# 6. Find similar reference observations
def retrieve_similar_cases(
    sensor_row: pd.DataFrame,
    res: Resources,
    k: int = 5,
) -> dict:
    """Nearest neighbours among REFERENCE dataset rows (same Type).
    Not maintenance history."""
    nn_by, ref_by, cutoff = res.neighbours
    t = str(sensor_row["type"].iloc[0]).upper()

    dist, idx = nn_by[t].kneighbors(res.nn_matrix(sensor_row), n_neighbors=k)
    ref, out = ref_by[t], []

    for d, i in zip(dist[0], idx[0]):
        if d > cutoff:
            continue

        r = ref.iloc[int(i)]
        out.append({
            "udi": int(r.udi),
            "type": r["type"],
            "distance": float(d),
            "machine_failure": int(r[TARGET]),
            "modes": [m.upper() for m in MODE_FLAGS if int(r[m]) == 1],
            "torque_nm": float(r.torque_nm),
            "tool_wear_min": float(r.tool_wear_min),
            "rot_speed_rpm": float(r.rot_speed_rpm),
        })

    base = float(res.reference[TARGET].mean())

    return {
        "available": bool(out),
        "k_requested": k,
        "neighbours": out,
        "n_failures": sum(n["machine_failure"] for n in out),
        "reference_failure_rate": base,
        "distance_cutoff": cutoff,
        "nearest_distance": float(dist[0][0]),
    }


# 7. Validate and cross-check evidence
def validate_evidence(
    *,
    triggered: bool,
    above_threshold: bool,
    anomaly_flagged: bool,
    deviations: list,
    explanation: dict,
    docs: list,
    hints: list,
    docs_by_hint: dict,
    similar: dict,
    retrieval_error: str | None = None,
) -> dict:
    """Deterministic cross-check of the evidence sources.
    Levels: none_triggered | insufficient | limited | supported."""

    signals = {
        "model_flag": above_threshold,
        "anomaly_flag": anomaly_flagged,
        "measurement_deviation": bool(deviations),
    }

    n = sum(signals.values())
    docs_ok, sim_ok = bool(docs), bool(similar.get("available"))

    if not triggered:
        level = "none_triggered"
    elif n >= 2 and docs_ok:
        level = "supported"
    elif n >= 1 and (docs_ok or sim_ok):
        level = "limited"
    else:
        level = "insufficient"

    warns = []

    if above_threshold and not deviations and not anomaly_flagged and triggered:
        warns.append(
            "The risk score is driven by a combination of features; no single measurement "
            "is extreme relative to the reference data."
        )

    if deviations and not above_threshold:
        warns.append(
            "Unusual measurements were found but the model's risk score is below the "
            "decision threshold."
        )

    if retrieval_error:
        warns.append(f"Document retrieval unavailable: {retrieval_error}")
    else:
        missing = [h for h in hints if not docs_by_hint.get(h)]
        if triggered and missing:
            warns.append(
                f"No sufficiently relevant documentation retrieved for: {', '.join(missing)}."
            )

    if triggered and not explanation.get("available"):
        warns.append(
            f"SHAP explanation unavailable: {explanation.get('error', 'unknown reason')}"
        )

    if triggered and not sim_ok:
        warns.append(
            "No sufficiently similar observations were found in the reference dataset."
        )

    if above_threshold and sim_ok and similar.get("n_failures", 0) == 0:
        warns.append(
            "None of the nearest reference observations were failures, despite the elevated score."
        )

    return {
        "level": level,
        "signals": signals,
        "supporting_signals": n,
        "warnings": warns,
    }


# 8. Report generation is implemented separately in machinemind.agent.report
