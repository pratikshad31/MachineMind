import re

import streamlit as st

import mm_charts
import mm_ui

MACHINE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _.\-]{0,63}$")

mm_ui.page_header("Upload & Analyze")
c = mm_ui.client()
health = mm_ui.require_api()


def show_validation(v: dict) -> None:
    if v["ok"]:
        st.success(f"File is valid: {v['n_rows']} rows.")
    else:
        st.error("The file has problems:")
        for e in v["errors"]:
            st.text("• " + e)
    for w in v.get("warnings", []):
        st.warning(w)


source = st.radio("Source", ["Upload a new CSV", "Use an earlier upload"], horizontal=True)

if source == "Upload a new CSV":
    machine_id = st.text_input("Machine ID (optional)", max_chars=64,
                               help="Letters, digits, space, _ . - only. Shown in the report as provided.")
    id_ok = (not machine_id) or bool(MACHINE_ID_RE.match(machine_id))
    if not id_ok:
        st.error("Machine ID may only contain letters, digits, space, _ . - (max 64 characters).")
    file = st.file_uploader("Sensor CSV (max 5 MB)", type=["csv"])
    st.caption("Required columns: type (L/M/H), air_temp_k, process_temp_k, rot_speed_rpm, torque_nm, "
               "tool_wear_min (original AI4I headers also accepted). Label and failure-mode columns are "
               "ignored and not stored.")
    b1, b2 = st.columns(2)
    disabled = file is None or not id_ok
    if b1.button("Check file only", disabled=disabled):
        v = mm_ui.api_call(c.validate, file.getvalue(), file.name)
        if v is not None:
            show_validation(v)
    if b2.button("Upload and analyze", type="primary", disabled=disabled):
        with st.spinner("Uploading..."):
            up = mm_ui.api_call(c.upload, file.getvalue(), file.name, machine_id or None)
        if up is not None:
            st.session_state["upload"] = up
            st.session_state.pop("analysis", None)
            st.session_state.pop("csv_bytes", None)
else:
    ups = mm_ui.api_call(c.list_uploads, limit=50) or []
    if not ups:
        st.info("No earlier uploads.")
    else:
        i = st.selectbox("Earlier upload", range(len(ups)), format_func=lambda k: (
            f"{ups[k]['created_at'][:16]} · {ups[k]['filename']} · {ups[k]['n_rows']} rows · "
            f"{ups[k]['machine_id'] or 'no machine'}"))
        if st.button("Load this upload"):
            st.session_state["upload"] = ups[i]
            st.session_state.pop("analysis", None)
            st.session_state.pop("csv_bytes", None)

up = st.session_state.get("upload")
if not up:
    mm_ui.stop_with_footer()

st.divider()
st.subheader("Current upload")
st.caption(f"{up['filename']} · {up['n_rows']} rows · machine: {up['machine_id'] or 'none'} · "
           f"id {up['id'][:8]}")
for w in up.get("warnings", []):
    st.warning(w)
if not health["model_loaded"]:
    st.warning("Model artefacts are not loaded, so this upload cannot be analysed yet.")
    mm_ui.stop_with_footer()

an = st.session_state.get("analysis")
if not an or an["upload_id"] != up["id"]:
    with st.spinner("Scoring readings..."):
        pred = mm_ui.api_call(c.predictions, up["id"], limit=500)
        anom = mm_ui.api_call(c.anomalies, up["id"], limit=500) if pred is not None else None
    if pred is None or anom is None:
        mm_ui.stop_with_footer()
    an = {"upload_id": up["id"], "pred": pred, "anom": anom}
    st.session_state["analysis"] = an
pred, anom = an["pred"], an["anom"]

m = st.columns(4)
m[0].metric("Rows", pred["n_rows"])
m[1].metric("At or above risk threshold", pred["n_above_threshold"])
m[2].metric("Flagged unusual", anom["n_flagged"])
m[3].metric("Decision threshold", f"{pred['threshold']:.3f}")
st.caption("Scores are calibrated probabilities." if pred["calibrated"] else
           "Scores are uncalibrated ranking scores, not probabilities. Read them as 'higher = riskier'.")

t1, t2 = st.tabs(["Failure risk", "Anomalies"])
with t1:
    st.plotly_chart(mm_charts.risk_bars(pred["rows"], pred["threshold"]))
    st.dataframe(mm_charts.rows_frame(pred["rows"][:50]))
    st.caption("Top rows by risk score (up to 50 shown).")
with t2:
    st.plotly_chart(mm_charts.anomaly_bars(anom["rows"], anom["flag_threshold"]))
    st.dataframe(mm_charts.rows_frame(anom["rows"][:50]))
    st.caption("An anomaly flag means 'unusual compared with reference data', not 'faulty'.")

st.divider()
st.subheader("Investigate a reading")
top_row = pred["rows"][0]["row"] + 1 if pred["rows"] else 1
choose = st.checkbox("Investigate a specific row instead of the highest-risk one")
row_number = None
if choose:
    row_number = st.number_input("Row number (1-based)", min_value=1, max_value=up["n_rows"],
                                 value=min(top_row, up["n_rows"]), step=1)
else:
    st.caption(f"Default: the highest-risk row (row {top_row}).")
use_llm = st.checkbox("Use the local LLM for the narrative text",
                      help="Needs Ollama running. Slow on CPU; falls back to the template report if it "
                           "fails or its output is rejected by the validation checks.")
if st.button("Start investigation", type="primary"):
    inv = mm_ui.api_call(c.create_investigation, up["id"],
                         int(row_number) - 1 if row_number is not None else None, use_llm)
    if inv is not None:
        st.session_state["investigation_id"] = inv["id"]
        st.switch_page("views/report.py")

st.divider()
if st.button("Prepare results CSV"):
    data = mm_ui.api_call(c.results_csv, up["id"])
    if data is not None:
        st.session_state["csv_bytes"] = data
if st.session_state.get("csv_bytes"):
    st.download_button("Download results CSV", st.session_state["csv_bytes"],
                       f"results_{up['id'][:8]}.csv", "text/csv")
mm_ui.footer()