import streamlit as st

import mm_charts
import mm_ui

mm_ui.page_header("History")
c = mm_ui.client()
mm_ui.require_api()

machines = mm_ui.api_call(c.list_machines, limit=500) or []
f1, f2, f3 = st.columns(3)
mid = f1.selectbox("Machine", ["All"] + [m["machine_id"] for m in machines])
status = f2.selectbox("Status", ["All", "succeeded", "failed", "running", "queued"])
limit = f3.slider("Max records", 10, 200, 50)

items = mm_ui.api_call(c.list_investigations, machine_id=None if mid == "All" else mid,
                       status=None if status == "All" else status, limit=limit) or []
if not items:
    st.info("No investigations match these filters.")
else:
    st.dataframe(mm_charts.history_frame(items))
    done = [i for i in items if i["status"] == "succeeded"]
    if done:
        c1, c2 = st.columns(2)
        c1.plotly_chart(mm_charts.score_over_time(done))
        c2.plotly_chart(mm_charts.count_bar(done, "risk_category", mm_charts.CATEGORY_ORDER, "Risk category"))
        st.caption("Each point is a separate analysis of an uploaded file. The dataset has no time "
                   "dimension, so this is not a sensor trend.")
        pick = st.selectbox("Open a report", range(len(done)), format_func=lambda k: (
            f"{done[k]['created_at'][:16]} · {done[k].get('machine_id') or 'no machine'} · "
            f"{done[k]['risk_category']} · {done[k]['id'][:8]}"))
        if st.button("Open report"):
            st.session_state["investigation_id"] = done[pick]["id"]
            st.switch_page("views/report.py")

with st.expander("Uploads"):
    ups = mm_ui.api_call(c.list_uploads, limit=50) or []
    st.dataframe(ups) if ups else st.write("No uploads yet.")
mm_ui.footer()