"""Thin HTTP client for the MachineMind API. Raises ApiError with user-safe messages."""
from __future__ import annotations

import os
from pathlib import Path

import httpx
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]


class ApiError(Exception):
    """status 0 means the API could not be reached at all."""

    def __init__(self, status: int, message: str, errors: list[str] | None = None):
        super().__init__(message)
        self.status, self.message, self.errors = status, message, errors or []


def load_config() -> dict:
    env = {**dotenv_values(ROOT / ".env"), **os.environ}   # real environment wins over .env
    return {"base_url": env.get("API_URL") or "http://127.0.0.1:8000", "api_key": env.get("API_KEY") or ""}


def _error(r: httpx.Response) -> ApiError:
    if r.status_code == 401:
        return ApiError(401, "The API rejected the API key. Check that API_KEY in .env is the same "
                             "one the API server was started with.")
    try:
        detail = r.json().get("detail")
    except Exception:
        detail = None
    if isinstance(detail, dict):
        return ApiError(r.status_code, str(detail.get("message", "Request failed.")),
                        [str(e) for e in detail.get("errors", [])])
    if isinstance(detail, list):   # FastAPI validation errors
        lines = [f"{'.'.join(str(x) for x in d.get('loc', []))}: {d.get('msg')}"
                 for d in detail if isinstance(d, dict)]
        return ApiError(r.status_code, "The request was not valid.", lines)
    return ApiError(r.status_code, str(detail) if detail else f"The API returned HTTP {r.status_code}.")


class ApiClient:
    def __init__(self, base_url: str | None = None, api_key: str | None = None,
                 http: httpx.Client | None = None, timeout: float = 60.0):
        cfg = load_config()
        self.base_url = (base_url or cfg["base_url"]).rstrip("/")
        self.api_key = api_key if api_key is not None else cfg["api_key"]
        self.http = http or httpx.Client(base_url=self.base_url, timeout=timeout)

    def _req(self, method: str, path: str, **kw) -> httpx.Response:
        try:
            r = self.http.request(method, path, headers={"X-API-Key": self.api_key}, **kw)
        except httpx.TimeoutException:
            raise ApiError(0, "The API did not answer in time.") from None
        except httpx.HTTPError:
            raise ApiError(0, f"Cannot reach the API at {self.base_url}. Is it running?") from None
        if r.status_code >= 400:
            raise _error(r)
        return r

    def _json(self, method: str, path: str, **kw):
        return self._req(method, path, **kw).json()

    # health never raises: the UI needs a status even when everything is down
    def health(self) -> dict:
        try:
            return self._json("GET", "/health")
        except ApiError:
            return {"status": "unreachable", "database": False, "model_loaded": False}

    def validate(self, data: bytes, filename: str) -> dict:
        return self._json("POST", "/validate", files={"file": (filename, data, "text/csv")})

    def upload(self, data: bytes, filename: str, machine_id: str | None = None) -> dict:
        return self._json("POST", "/uploads", files={"file": (filename, data, "text/csv")},
                          data={"machine_id": machine_id} if machine_id else None)

    def list_uploads(self, limit: int = 50) -> list:
        return self._json("GET", "/uploads", params={"limit": limit})

    def predictions(self, upload_id: str, limit: int = 500) -> dict:
        return self._json("GET", f"/uploads/{upload_id}/predictions", params={"limit": limit})

    def anomalies(self, upload_id: str, limit: int = 500) -> dict:
        return self._json("GET", f"/uploads/{upload_id}/anomalies", params={"limit": limit})

    def results_csv(self, upload_id: str) -> bytes:
        return self._req("GET", f"/uploads/{upload_id}/results.csv").content

    def create_investigation(self, upload_id: str, row_index: int | None, use_llm: bool) -> dict:
        return self._json("POST", "/investigations",
                          json={"upload_id": upload_id, "row_index": row_index, "use_llm": use_llm})

    def get_investigation(self, investigation_id: str) -> dict:
        return self._json("GET", f"/investigations/{investigation_id}")

    def list_investigations(self, machine_id: str | None = None, status: str | None = None,
                            limit: int = 50) -> list:
        params = {k: v for k, v in {"machine_id": machine_id, "status": status, "limit": limit}.items()
                  if v is not None}
        return self._json("GET", "/investigations", params=params)

    def get_report(self, report_id: str) -> dict:
        return self._json("GET", f"/reports/{report_id}")

    def report_markdown(self, report_id: str) -> str:
        return self._req("GET", f"/reports/{report_id}/markdown").text

    def list_machines(self, limit: int = 100) -> list:
        return self._json("GET", "/machines", params={"limit": limit})

    def list_documents(self) -> list:
        return self._json("GET", "/documents")

    def search_documents(self, q: str, machine_type: str | None = None, k: int = 4) -> dict:
        params = {"q": q, "k": k, **({"machine_type": machine_type} if machine_type else {})}
        return self._json("GET", "/documents/search", params=params)