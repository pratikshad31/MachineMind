"""Streamlit helpers shared by all pages: client, banner, footer, error handling."""
from __future__ import annotations

import re

import streamlit as st

from mm_client import ApiClient, ApiError

BANNER = ("Decision-support prototype. The models and reference data are synthetic (AI4I 2020). Reports "
          "are suggestions for qualified personnel: they do not predict that a machine will fail, do not "
          "verify its physical condition, and do not authorise repairs.")
FOOTER = ("Dataset: AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository, "
          "CC BY 4.0 (https://archive.ics.uci.edu/dataset/601/ai4i). The data is synthetic: results do "
          "not demonstrate real-world industrial performance.")


@st.cache_resource
def client() -> ApiClient:
    return ApiClient()


@st.cache_data(ttl=10, show_spinner=False)
def cached_health(_c: ApiClient) -> dict:
    return _c.health()


def md_escape(text: str) -> str:
    """Escape Markdown syntax in text that came from files or documents."""
    return re.sub(r"([\\`*_{}\[\]()#+\-.!|>~$])", r"\\\1", str(text))


def page_header(title: str) -> None:
    st.title(title)
    st.info(BANNER)


def footer() -> None:
    st.divider()
    st.caption(FOOTER)


def stop_with_footer() -> None:
    footer()
    st.stop()


def api_call(fn, *args, **kwargs):
    """Call the API; on failure show a clear message and return None."""
    try:
        return fn(*args, **kwargs)
    except ApiError as exc:
        st.error(exc.message)
        for line in exc.errors[:10]:
            st.text("• " + line)
        return None


def require_api() -> dict:
    c = client()
    h = cached_health(c)
    if h["status"] == "unreachable":
        st.error(f"Cannot reach the MachineMind API at {c.base_url}.")
        st.code("uvicorn api.main:app --host 127.0.0.1 --port 8000", language="powershell")
        stop_with_footer()
    return h


def sidebar_status() -> None:
    c = client()
    h = cached_health(c)
    with st.sidebar:
        st.markdown("### Connection")
        if not c.api_key:
            st.warning("API_KEY is not set in .env.")
        if h["status"] == "unreachable":
            st.error("API: unreachable")
        else:
            st.success("API: online")
            st.write(f"Database: {'ok' if h['database'] else 'unavailable'}")
            st.write(f"Model artefacts: {'loaded' if h['model_loaded'] else 'NOT loaded'}")
        st.caption(c.base_url)
        st.caption("Synthetic data. Decision support only.")