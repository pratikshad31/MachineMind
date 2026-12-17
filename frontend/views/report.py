import re
import time

import pandas as pd
import streamlit as st

import mm_ui
from mm_report import render_report

mm_ui.page_header("Investigation Report")
c = mm_ui.client()
mm_ui.require_api()

history = mm_ui.api_call(c.list_investigations, limit=50) or []
current = st.session_state.get("investigation_id")
options = [h["id"] for h in history]
if current and current not in options:
    options.insert(0, current)
if not options:
    st.info("No investigations yet. Start one from **Upload & Analyze**.")
    mm_ui.stop_with_footer()

labels = {h["id"]: f"{h['created_at'][:16]} · {h.get('machine_id') or 'no machine'} · {h['status']}"
          f" · {h.get('risk_category') or '-'}" for h in history}
chosen = st.selectbox("Investigation", options, index=options.index(current) if current in options else 0,
                      format_func=lambda i: labels.get(i, f"{i[:8]} (just started)"))
with st.expander("Open by ID"):
    typed = st.text_input("Investigation ID (32 characters)", max_chars=32)
    if typed and re.fullmatch(r"[0-9a-f]{32}", typed):
        chosen = typed
    elif typed:
        st.error("An investigation ID is 32 lowercase hex characters.")
st.session_state["investigation_id"] = chosen

inv = mm_ui.api_call(c.get_investigation, chosen)
if inv is None:
    mm_ui.stop_with_footer()

if inv["status"] in {"queued", "running"}:
    started = pd.to_datetime(inv["created_at"], utc=True)
    elapsed = int((pd.Timestamp.now(tz="UTC") - started).total_seconds())
    st.info(f"Status: **{inv['status']}** ({elapsed}s since it was queued). "
            + ("The local LLM can take minutes on this CPU. " if inv["use_llm"] else "")
            + "Only one investigation runs at a time.")
    if st.toggle("Auto-refresh", value=True):
        time.sleep(2)
        st.rerun()
    st.button("Refresh now")
    mm_ui.stop_with_footer()

if inv["status"] == "failed":
    st.error(inv["error"] or "The investigation failed.")
    mm_ui.stop_with_footer()

report = mm_ui.api_call(c.get_report, inv["report_id"])
if report is None:
    mm_ui.stop_with_footer()
md = mm_ui.api_call(c.report_markdown, report["id"])
if md is not None:
    st.download_button("Download report (Markdown)", md, f"investigation_{chosen[:8]}.md", "text/markdown")
render_report(report["report"], inv)
mm_ui.footer()