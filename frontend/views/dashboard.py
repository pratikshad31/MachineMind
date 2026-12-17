import streamlit as st

import mm_charts
import mm_ui

mm_ui.page_header("Dashboard")
c = mm_ui.client()
health = mm_ui.require_api()

a, b, d = st.columns(3)
a.metric("API", "online")
b.metric("Database", "ok" if health["database"] else "unavailable")
d.metric("Model artefacts", "loaded" if health["model_loaded"] else "not loaded")
if not health["model_loaded"]:
    st.warning("Model artefacts are not loaded: analysis and investigations are disabled. Run "
               "scripts/train.py and scripts/train_anomaly.py, then restart the API.")

machines = mm_ui.api_call(c.list_machines, limit=500) or []
uploads = mm_ui.api_call(c.list_uploads, limit=200) or []
history = mm_ui.api_call(c.list_investigations, limit=200) or []
done = [h for h in history if h["status"] == "succeeded"]

m = st.columns(4)
m[0].metric("Machines registered", len(machines))
m[1].metric("Uploads (latest 200)", len(uploads))
m[2].metric("Investigations (latest 200)", len(history))
m[3].metric("Failed investigations", sum(h["status"] == "failed" for h in history))

if done:
    c1, c2, c3 = st.columns(3)
    c1.plotly_chart(mm_charts.count_bar(done, "risk_category", mm_charts.CATEGORY_ORDER, "Risk category"))
    c2.plotly_chart(mm_charts.count_bar(done, "evidence_level", mm_charts.LEVEL_ORDER, "Evidence level"))
    c3.plotly_chart(mm_charts.count_bar(done, "generation_mode", mm_charts.MODE_ORDER, "Report mode"))
    st.subheader("Most recent investigations")
    st.dataframe(mm_charts.history_frame(history[:10]))
else:
    st.info("No completed investigations yet. Go to **Upload & Analyze** to start.")

with st.expander("How this works, and its limits"):
    st.markdown(
        "1. Upload a CSV of sensor readings (type, air/process temperature, rotational speed, torque, tool wear).\n"
        "2. The file is validated; the model scores every row and an anomaly detector flags unusual readings.\n"
        "3. You start an investigation on one reading (the highest-risk one by default).\n"
        "4. The report combines the model score, SHAP explanation, comparison with reference data, "
        "retrieved general documentation and similar reference rows, with sources and uncertainty.\n\n"
        "**Limits:** trained on synthetic data; documentation is general and not specific to your machine; "
        "no sensor trends (the dataset has no time dimension); one reading is examined per investigation.")
mm_ui.footer()