import streamlit as st

st.set_page_config(page_title="MachineMind", page_icon="🛠️", layout="wide")

import mm_ui  # noqa: E402  (after set_page_config, which must be the first Streamlit call)

pages = [
    st.Page("views/dashboard.py", title="Dashboard", default=True),
    st.Page("views/upload.py", title="Upload & Analyze"),
    st.Page("views/report.py", title="Investigation Report"),
    st.Page("views/docsearch.py", title="Document Search"),
    st.Page("views/history.py", title="History"),
]
page = st.navigation(pages)
mm_ui.sidebar_status()
page.run()