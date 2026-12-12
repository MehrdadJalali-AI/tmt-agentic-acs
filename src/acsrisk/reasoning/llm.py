"""Local LLM client (OpenAI-compatible API of vLLM or Ollama). Refuses any non-local endpoint."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from urllib.parse import urlparse

LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


class LocalLLM:
    def __init__(self, cfg: dict):
        r = cfg["reasoning"]
        host = urlparse(r["endpoint"]).hostname
        if host not in LOCAL_HOSTS:
            raise ValueError(f"Refusing non-local LLM endpoint {r['endpoint']!r}: MIMIC-derived data must not "
                             "leave the server (PhysioNet DUA). Use a local vLLM/Ollama server.")
        self.url = r["endpoint"].rstrip("/") + "/chat/completions"
        self.model, self.temperature = r["model"], r["temperature"]
        self.max_tokens, self.timeout = r["max_tokens"], r["timeout_s"]
        self.schema_ok = True
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # never route via a proxy

    def _post(self, payload: dict) -> dict:
        req = urllib.request.Request(self.url, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        with self.opener.open(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode())

    def chat(self, system: str, user: str, schema: dict | None = None) -> tuple[str, float]:
        payload = {"model": self.model, "temperature": self.temperature, "max_tokens": self.max_tokens,
                   "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if schema is not None and self.schema_ok:
            payload["response_format"] = {"type": "json_schema",
                                          "json_schema": {"name": "explanation", "schema": schema, "strict": True}}
        t0 = time.time()
        try:
            out = self._post(payload)
        except urllib.error.HTTPError as exc:
            if schema is not None and exc.code in (400, 422):      # server without json_schema support
                self.schema_ok = False
                payload.pop("response_format", None)
                out = self._post(payload)
            else:
                raise
        return out["choices"][0]["message"]["content"], time.time() - t0

    def ping(self) -> bool:
        try:
            self.chat("Reply with OK.", "OK?")
            return True
        except Exception:
            return False
