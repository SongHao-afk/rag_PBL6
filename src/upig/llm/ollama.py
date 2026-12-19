"""Minimal client for a local Ollama server (``/api/chat``, ``/api/tags``).

``format`` may be a JSON schema: Ollama then constrains decoding to that schema, so even a small
model returns parseable JSON with only the allowed citation ids.
"""
from __future__ import annotations

from dataclasses import dataclass

import requests


class OllamaError(RuntimeError):
    pass


@dataclass
class ChatResult:
    content: str
    model: str
    prompt_tokens: int
    output_tokens: int
    total_s: float
    load_s: float
    tokens_per_s: float


class OllamaClient:
    def __init__(self, base_url: str = "http://localhost:11434", model: str = "qwen2.5:1.5b-instruct", *,
                 timeout_s: float = 180.0, keep_alive: str = "10m", session: requests.Session | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_s = timeout_s
        self.keep_alive = keep_alive
        self.session = session or requests.Session()

    @classmethod
    def from_settings(cls, settings, *, model: str | None = None) -> "OllamaClient":
        return cls(settings.ollama_url, model or settings.llm_model, timeout_s=settings.llm_timeout_s,
                   keep_alive=settings.llm_keep_alive)

    def list_models(self) -> list[str]:
        try:
            r = self.session.get(f"{self.base_url}/api/tags", timeout=10)
            r.raise_for_status()
        except requests.RequestException as e:
            raise OllamaError(f"Ollama is not reachable at {self.base_url} ({e}). Start it with: ollama serve") from e
        return [m.get("name", "") for m in r.json().get("models", [])]

    def ensure_model(self) -> None:
        names = self.list_models()
        if self.model not in names and f"{self.model}:latest" not in names:
            raise OllamaError(f"Model '{self.model}' is not installed in Ollama. Run: ollama pull {self.model}")

    def chat(self, messages: list[dict], *, format: dict | str | None = None, temperature: float = 0.0,
             num_ctx: int = 4096, num_predict: int = 700, seed: int = 0) -> ChatResult:
        body = {"model": self.model, "messages": messages, "stream": False, "keep_alive": self.keep_alive,
                "options": {"temperature": temperature, "num_ctx": num_ctx, "num_predict": num_predict, "seed": seed}}
        if format is not None:
            body["format"] = format
        try:
            r = self.session.post(f"{self.base_url}/api/chat", json=body, timeout=self.timeout_s)
        except requests.RequestException as e:
            raise OllamaError(f"Ollama request failed: {e}") from e
        if r.status_code != 200:
            raise OllamaError(f"Ollama returned HTTP {r.status_code}: {r.text[:300]}")
        data = r.json()
        eval_s = data.get("eval_duration", 0) / 1e9
        out = int(data.get("eval_count", 0))
        return ChatResult(content=(data.get("message") or {}).get("content", ""), model=data.get("model", self.model),
                          prompt_tokens=int(data.get("prompt_eval_count", 0)), output_tokens=out,
                          total_s=data.get("total_duration", 0) / 1e9, load_s=data.get("load_duration", 0) / 1e9,
                          tokens_per_s=out / eval_s if eval_s > 0 else 0.0)
