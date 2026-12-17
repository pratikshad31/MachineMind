"""Render an investigation report (the JSON from GET /reports/{id}) with native Streamlit components."""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

import mm_charts
from mm_ui import md_escape


def render_report(rep: dict, inv: dict | None = None) -> None:
    mi, p, an, u, g = rep["machine"], rep["prediction"], rep["anomaly"], rep["uncertainty"], rep["generation"]
    ev = {e["id"]: e for e in rep["evidence"]}

    st.subheader("A. Machine information")
    a = st.columns(4)
    a[0].metric("Machine ID (as provided)", mi["machine_id"])
    a[1].metric("Machine type", mi["machine_type"])
    a[2].metric("Readings analysed", mi["n_readings"])
    a[3].metric("Examined row (1-based)", mi["examined_row"])
    st.caption(f"Analysed (UTC): {mi['analysed_at_utc']}. {mi['note']}")

    k = st.columns(4)
    k[0].metric("Risk score" if not p["calibrated"] else "Failure probability",
                f"{p['risk_score']:.3f}" if not p["calibrated"] else f"{p['risk_score'] * 100:.1f}%")
    k[1].metric("Risk category", p["risk_category"])
    k[2].metric("Evidence level", u["evidence_level"])
    k[3].metric("Report mode", g["mode"])
    if g["mode"] == "llm":
        st.info(f"Narrative text written by local model {g['llm_model']}. Numbers, citations and "
                "inspection steps are assembled by code.")
    elif g.get("fallback_reason"):
        st.caption(f"Template report used (LLM fallback reason: {g['fallback_reason']}).")

    st.subheader("Summary")
    st.write(rep["summary"])

    tabs = st.tabs(["B. Prediction", "C. Anomalies", "D. Explanation", "E. Possible causes",
                    "F. Inspection steps", "G. Sources & uncertainty", "Technical"])

    with tabs[0]:
        st.write(p["statement"])
        st.plotly_chart(mm_charts.score_gauge(p["risk_score"], p["decision_threshold"]))
        st.caption(f"{p['batch_n_above_threshold']} reading(s) in this upload are at or above the threshold.")
        for lim in p["limitations"]:
            st.markdown("- " + lim)

    with tabs[1]:
        st.write(f"Flagged as unusual: **{'yes' if an['flagged'] else 'no'}** "
                 f"(score {an['score']:.3f}, flag threshold {an['flag_threshold']:.3f}). "
                 f"{an['batch_n_flagged']} reading(s) flagged in this upload.")
        if an["deviations"]:
            st.plotly_chart(mm_charts.deviation_bars(an["deviations"]))
            for e in rep["evidence"]:
                if e["kind"] == "measurement":
                    st.markdown(f"- **{e['id']}**: {e['text']}")
        else:
            st.write("No individual measurement deviates strongly from the reference data.")
        st.caption("Trends: " + an["trend_note"])

    with tabs[2]:
        ex = rep["explanation"]
        if ex["available"] and ex["items"]:
            for t in ex["items"]:
                st.markdown("- " + t)
        else:
            st.write("Explanation not available for this reading.")
        st.caption(ex["note"])

    with tabs[3]:
        st.caption("Possible contributing factors suggested by the evidence. None is confirmed.")
        if not rep["possible_causes"]:
            st.write("None suggested: no investigation was triggered for this reading.")
        for c in rep["possible_causes"]:
            with st.container(border=True):
                st.markdown(f"**{c['title']}**")
                st.write(c["explanation"])
                with st.expander("Evidence used"):
                    for i in c["evidence_ids"]:
                        st.text(f"{i}: {ev[i]['text'] if i in ev else '(not found)'}")
        sim = rep["similar_observations"]
        st.markdown("**Similar reference observations**")
        st.write(sim["summary"])
        st.caption(sim["note"])
        if sim["neighbours"]:
            df = pd.DataFrame(sim["neighbours"])
            df["modes"] = df["modes"].map(lambda m: ", ".join(m) if m else "-")
            st.dataframe(df.rename(columns={"udi": "reference row (UDI)"}))

    with tabs[4]:
        st.caption("Suggestions for qualified personnel. Follow site safety procedures.")
        if not rep["inspection_steps"]:
            st.write("None suggested.")
        for s in rep["inspection_steps"]:
            st.markdown("- " + s["text"] + (f" *(supported by {', '.join(s['supported_by'])})*"
                                            if s["supported_by"] else ""))

    with tabs[5]:
        st.markdown("**Sources** (citations are built from document metadata by code)")
        if not rep["sources"]:
            st.write("No relevant documentation retrieved (insufficient documentation).")
        for s in rep["sources"]:
            st.markdown(f"**[{s['ref']}]** " + md_escape(s["citation"]))
            with st.expander(f"Excerpt {s['ref']} (similarity {s['similarity']:.2f})"):
                st.text(s["excerpt"])
        st.markdown("**Uncertainty**")
        st.write(f"{u['evidence_level']}: {u['evidence_level_text']}")
        for w in u["warnings"]:
            st.warning(w)
        for m in u["missing_information"]:
            st.markdown("- Missing: " + m)
        for t in u["statements"]:
            st.caption(t)

    with tabs[6]:
        if inv:
            st.write("Path taken:", " → ".join(inv.get("trace") or []))
            st.write("Timings (s):", inv.get("timings") or {})
        st.write("Generation:", g)
        st.dataframe(pd.DataFrame(rep["evidence"]))
        with st.expander("Raw report JSON"):
            st.json(rep)
        st.download_button("Download JSON", json.dumps(rep, indent=2), "investigation_report.json",
                           "application/json")