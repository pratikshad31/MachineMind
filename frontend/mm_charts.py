"""Pure helpers: Plotly figures and DataFrames from API payloads. No Streamlit import."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

COLORS = {"high": "#d62728", "elevated": "#ff7f0e", "low": "#2ca02c"}
CATEGORY_ORDER = ["high", "elevated", "low"]
LEVEL_ORDER = ["supported", "limited", "insufficient", "none_triggered"]
MODE_ORDER = ["template", "llm"]
NEUTRAL = "#1f77b4"


def _finish(fig: go.Figure, title: str, height: int = 320) -> go.Figure:
    fig.update_layout(title=title, height=height, margin=dict(l=10, r=10, t=50, b=10),
                      showlegend=False)
    return fig


def risk_bars(rows: list[dict], threshold: float, top: int = 20) -> go.Figure:
    rows = rows[:top]
    fig = go.Figure(go.Bar(
        x=[f"row {r['row'] + 1}" for r in rows], y=[r["risk_probability"] for r in rows],
        marker_color=[COLORS["high"] if r["above_threshold"] else COLORS["low"] for r in rows]))
    fig.add_hline(y=threshold, line_dash="dash", annotation_text=f"decision threshold {threshold:.3f}")
    fig.update_yaxes(title="risk score", range=[0, 1.05])
    return _finish(fig, f"Top {len(rows)} readings by risk score (red = at or above threshold)")


def anomaly_bars(rows: list[dict], threshold: float, top: int = 20) -> go.Figure:
    rows = rows[:top]
    fig = go.Figure(go.Bar(
        x=[f"row {r['row'] + 1}" for r in rows], y=[r["anomaly_score"] for r in rows],
        marker_color=[COLORS["high"] if r["is_anomaly"] else NEUTRAL for r in rows]))
    fig.add_hline(y=threshold, line_dash="dash", annotation_text=f"flag threshold {threshold:.3f}")
    fig.update_yaxes(title="anomaly score")
    return _finish(fig, f"Top {len(rows)} most unusual readings (red = flagged)")


def deviation_bars(deviations: list[dict], z_limit: float = 3.0) -> go.Figure:
    labels = [d["feature"].replace("_", " ") for d in deviations]
    fig = go.Figure(go.Bar(x=[d["robust_z"] for d in deviations], y=labels, orientation="h",
                           marker_color=COLORS["high"]))
    for z in (-z_limit, z_limit):
        fig.add_vline(x=z, line_dash="dot")
    fig.update_xaxes(title="robust z-score vs reference data")
    return _finish(fig, "Measurements far from the reference data", 120 + 45 * len(deviations))


def score_gauge(score: float, threshold: float) -> go.Figure:
    fig = go.Figure(go.Bar(x=[score], y=[""], orientation="h", marker_color=NEUTRAL))
    fig.add_vline(x=threshold, line_dash="dash", annotation_text="decision threshold")
    fig.update_xaxes(range=[0, 1])
    return _finish(fig, "Risk score", 170)


def count_bar(items: list[dict], key: str, order: list[str], title: str) -> go.Figure:
    values = [i.get(key) for i in items if i.get(key) is not None]
    cats = order + sorted({v for v in values if v not in order})
    fig = go.Figure(go.Bar(x=cats, y=[values.count(c) for c in cats],
                           marker_color=[COLORS.get(c, NEUTRAL) for c in cats]))
    fig.update_yaxes(title="count", dtick=1)
    return _finish(fig, title, 280)


def score_over_time(items: list[dict]) -> go.Figure:
    fig = go.Figure()
    for cat in CATEGORY_ORDER:
        sub = [i for i in items if i.get("risk_category") == cat and i.get("risk_score") is not None]
        if sub:
            fig.add_trace(go.Scatter(x=[i["created_at"] for i in sub], y=[i["risk_score"] for i in sub],
                                     mode="markers", name=cat, marker=dict(color=COLORS[cat], size=10),
                                     text=[i["id"][:8] for i in sub]))
    fig.update_yaxes(title="risk score of the examined reading", range=[0, 1.05])
    fig.update_layout(title="Analysis history (one point per investigation, NOT a sensor trend)",
                      height=320, margin=dict(l=10, r=10, t=50, b=10))
    return fig

def similarity_bars(
    hits: list[dict],
    min_similarity: float | None = None
) -> go.Figure:
    fig = go.Figure(
        go.Bar(
            x=[f"{h['doc_id']} · {h['section'] or 'n/a'}" for h in hits],
            y=[h["similarity"] for h in hits],
            marker_color=NEUTRAL
        )
    )

    if min_similarity is not None:
        fig.add_hline(
            y=min_similarity,
            line_dash="dash",
            annotation_text="Minimum similarity"
        )

    fig.update_yaxes(title="cosine similarity")
    return _finish(fig, "Similarity of retrieved passages", 300)

ROW_COLUMNS = ["row (1-based)", "type", "air_temp_k", "process_temp_k", "rot_speed_rpm", "torque_nm",
               "tool_wear_min", "risk_probability", "risk_category", "anomaly_score", "is_anomaly"]


def rows_frame(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df.insert(0, "row (1-based)", df["row"] + 1)
    return df[[c for c in ROW_COLUMNS if c in df.columns]]


def history_frame(items: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(items)
    if df.empty:
        return df
    df["created"] = pd.to_datetime(df["created_at"], utc=True).dt.strftime("%Y-%m-%d %H:%M")
    return df.reindex(columns=["created", "machine_id", "status", "risk_category", "risk_score",
                               "evidence_level", "generation_mode", "id"])