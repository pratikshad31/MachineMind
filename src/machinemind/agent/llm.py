
"""Minimal Ollama client over HTTP (stdlib only). Everything is local."""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request

from machinemind.config import LLM_TIMEOUT_S, OLLAMA_MODEL, OLLAMA_URL


class LLMError(RuntimeError):
    pass


class OllamaClient:
    def __init__(
        self,
        base_url=OLLAMA_URL,
        model=OLLAMA_MODEL,
        timeout=LLM_TIMEOUT_S,
        num_predict=450,
        num_ctx=2048
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.num_predict = num_predict
        self.num_ctx = num_ctx

    def _request(self, path: str, payload: dict | None, timeout: float) -> dict:
        data = json.dumps(payload).encode() if payload is not None else None

        req = urllib.request.Request(
            self.base_url + path,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST" if data else "GET"
        )

        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))

        except (
            urllib.error.URLError,
            OSError,
            json.JSONDecodeError
        ) as exc:
            raise LLMError(f"{type(exc).__name__}: {exc}") from exc

    def is_available(self) -> bool:
        """Server reachable AND the model is pulled."""
        try:
            names = {
                m.get("name", "")
                for m in self._request("/api/tags", None, 2).get("models", [])
            }

        except LLMError:
            return False

        return (
            self.model in names
            or f"{self.model}:latest" in names
        )

    def chat_json(self, messages: list[dict]) -> tuple[str, dict]:
        """Returns content and usage statistics."""
        t0 = time.perf_counter()

        out = self._request(
            "/api/chat",
            {
                "model": self.model,
                "messages": messages,
                "stream": False,
                "format": "json",
                "keep_alive": "2m",
                "options": {
                    "temperature": 0,
                    "num_predict": self.num_predict,
                    "num_ctx": self.num_ctx
                }
            },
            self.timeout
        )

        content = (out.get("message") or {}).get("content", "")

        if not content:
            raise LLMError("empty response")

        return content, {
            "prompt_tokens": int(out.get("prompt_eval_count", 0)),
            "completion_tokens": int(out.get("eval_count", 0)),
            "seconds": time.perf_counter() - t0
        }
