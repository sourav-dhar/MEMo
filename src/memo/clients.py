"""LLM clients: one OpenAI-compatible implementation covers Groq, Gemini,
Anthropic, and any vLLM endpoint; a FakeClient keeps every test offline.

Each paid call is cached in sqlite (keyed on model + temperature + messages)
and recorded in the cost ledger before the response is returned.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import sqlite3
import threading
from pathlib import Path
from typing import Protocol

from memo.config import RoleConfig, estimate_usd, price
from memo.ledger import Ledger


class Chat(Protocol):
    def complete(self, messages: list[dict], temperature: float, max_tokens: int = 1024) -> str: ...


class FakeClient:
    """Scripted responses for tests. A list plays in order; a dict maps
    a substring of the last user message to its response."""

    def __init__(self, responses: list[str] | dict[str, str]):
        self.responses = responses
        self.calls: list[dict] = []
        self._i = 0

    def complete(self, messages: list[dict], temperature: float, max_tokens: int = 1024) -> str:
        self.calls.append(
            {"messages": messages, "temperature": temperature, "max_tokens": max_tokens}
        )
        if isinstance(self.responses, dict):
            last = messages[-1]["content"]
            for key, value in self.responses.items():
                if key in last:
                    return value
            raise KeyError(f"FakeClient has no response for: {last[:120]!r}")
        out = self.responses[self._i]
        self._i += 1
        return out


class OpenAICompatClient:
    def __init__(
        self,
        cfg: RoleConfig,
        ledger: Ledger,
        cache_path: Path | str,
        kind: str,
        cap: float | None = None,
        extra_body: dict | None = None,
    ):
        self.extra_body = extra_body if extra_body is not None else cfg.extra_body
        self._lock = threading.Lock()
        self.cfg = cfg
        self.ledger = ledger
        self.kind = kind
        self.cap = cap
        self._db = sqlite3.connect(str(cache_path), check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, value TEXT)")
        self._db.commit()
        self._sdk = None

    def invalidate(self, messages: list[dict], temperature: float, max_tokens: int = 1024) -> None:
        """Drop one cached reply (e.g. a judge reply that failed to parse) so a retry really
        reaches the model instead of replaying the same bad text."""
        key = self._cache_key(messages, temperature, max_tokens)
        with self._lock:
            self._db.execute("DELETE FROM cache WHERE key = ?", (key,))
            self._db.commit()

    def close(self) -> None:
        self._db.close()

    def __enter__(self) -> OpenAICompatClient:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self) -> None:
        with contextlib.suppress(Exception):  # interpreter shutdown or already closed
            self._db.close()

    def _cache_key(self, messages: list[dict], temperature: float, max_tokens: int) -> str:
        payload = json.dumps([self.cfg.model, temperature, max_tokens, messages], sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()

    def _api_call(
        self, messages: list[dict], temperature: float, max_tokens: int
    ) -> tuple[str, int, int]:
        """Returns (text, prompt_tokens, completion_tokens). Monkeypatched in tests."""
        if self._sdk is None:
            from openai import OpenAI

            self._sdk = OpenAI(base_url=self.cfg.base_url, api_key=self.cfg.api_key)
        kwargs = dict(model=self.cfg.model, messages=messages, max_tokens=max_tokens)
        if self.extra_body:
            kwargs["extra_body"] = self.extra_body
        # Newer models reject parameters older ones need. Adapt once per distinct complaint:
        # Claude 5.x rejects `temperature`; GPT-5 rejects `max_tokens` (wants max_completion_tokens).
        send_temperature = True
        for _ in range(3):
            try:
                extra = {"temperature": temperature} if send_temperature else {}
                resp = self._sdk.chat.completions.create(**extra, **kwargs)
                break
            except Exception as exc:
                msg = str(exc).lower()
                if send_temperature and "temperature" in msg:
                    send_temperature = False
                elif "max_tokens" in kwargs and "max_completion_tokens" in msg:
                    kwargs["max_completion_tokens"] = kwargs.pop("max_tokens")
                else:
                    raise
        else:  # pragma: no cover - three different rejections in a row
            raise RuntimeError(
                f"{self.cfg.model}: request still rejected after adapting parameters"
            )
        usage = resp.usage
        return (
            resp.choices[0].message.content or "",
            usage.prompt_tokens if usage else 0,
            usage.completion_tokens if usage else 0,
        )

    def complete(self, messages: list[dict], temperature: float, max_tokens: int = 1024) -> str:
        key = self._cache_key(messages, temperature, max_tokens)
        with self._lock:
            row = self._db.execute("SELECT value FROM cache WHERE key = ?", (key,)).fetchone()
        if row is not None:
            return row[0]

        est = estimate_usd(self.cfg.model, messages, max_tokens)  # raises for unpriced models
        with self.ledger.reserve(self.kind, est, self.cap):
            try:
                text, prompt_tokens, completion_tokens = self._api_call(
                    messages, temperature, max_tokens
                )
            except Exception as exc:
                self.ledger.record(
                    self.kind, self.cfg.model, 0.0, {"error": f"{type(exc).__name__}: {exc}"[:300]}
                )
                raise
            if prompt_tokens == 0 and completion_tokens == 0:
                usd, usage = est, "missing: charged worst-case estimate"
            else:
                usd, usage = price(self.cfg.model, prompt_tokens, completion_tokens), "reported"
            self.ledger.record(
                self.kind,
                self.cfg.model,
                usd,
                {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "usage": usage,
                },
            )
        if not text.strip():
            raise RuntimeError(
                f"empty completion from {self.cfg.model} (ledgered, not cached); "
                "likely truncated by max_tokens or spent on hidden reasoning"
            )
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO cache VALUES (?, ?)", (key, text))
            self._db.commit()
        return text
