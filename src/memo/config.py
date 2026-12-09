"""Env-driven configuration for providers, roles, and budget caps."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# Phase 002 hard caps (USD), per docs/superpowers/plans/2026-12-07-phase-002-artifact.md
# raised 8 -> 14 for the attribution-aware regeneration (#8): the first dataset cost $5.76 and the
# cap is cumulative per kind, so a second full pass needs headroom. Every call is still reserved.
SYNTH_CAP = 14.0
TRAIN_CAP = 10.0
EVAL_CAP = 5.0
EVALREVIEW_CAP = 10.0  # two reviewer models over every eval-v2 item
DRAFT_CAP = 6.0  # drafting eval questions (Sonnet 5.5): generation + unanswerable verification
JUDGE_CAP = 8.0  # Sonnet 5.5 primary judge + Opus 5.5 audit sample (raised 6->8 for the eval-v2 six-system run)
COLLECT_CAP = 3.0
# Tavily 'advanced' search = 2 credits; ~$0.008/credit on pay-as-you-go (estimate, deliberately high)
TAVILY_USD_PER_SEARCH = 0.016

# USD per 1M tokens (input, output). Free tiers are 0; paid entries from provider price pages.
PRICES: dict[str, tuple[float, float]] = {
    "qwen/qwen3.8-27b": (0.0, 0.0),  # Groq free tier
    "gemini-2.5-flash": (0.0, 0.0),  # Gemini free tier
    "gemini-2.5-flash-lite": (0.0, 0.0),  # Gemini free tier
    # Anthropic prices below are ESTIMATES (5.x pricing not verified); caps bound the risk.
    "claude-haiku-5-5": (1.0, 5.0),
    "claude-sonnet-5-5": (3.0, 15.0),
    "claude-opus-5-5": (15.0, 75.0),  # estimate
    # reviewers for eval v2 (prices are conservative ESTIMATES, deliberately on the high side)
    "gpt-5.2": (2.5, 20.0),
    "gemini-3.1-pro-preview": (2.5, 15.0),
}


class UnknownModelPrice(KeyError):
    """A model with no entry in PRICES. Refusing is the safe default: pricing it at $0
    would silently disable every budget cap."""


def price(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    try:
        inp, out = PRICES[model]
    except KeyError:
        raise UnknownModelPrice(
            f"no price for model {model!r}; add it to PRICES (use (0.0, 0.0) only if it is truly free)"
        ) from None
    return (prompt_tokens * inp + completion_tokens * out) / 1_000_000


def estimate_usd(model: str, messages: list[dict], max_tokens: int) -> float:
    """Worst-case cost of one call: prompt size (~3 chars/token) plus the full max_tokens."""
    prompt_tokens = sum(len(m.get("content", "")) for m in messages) // 3 + 1
    return price(model, prompt_tokens, max_tokens)


def _json_env(name: str) -> dict | None:
    raw = os.environ.get(name)
    return json.loads(raw) if raw else None


@dataclass
class RoleConfig:
    base_url: str
    api_key: str
    model: str
    extra_body: dict | None = None  # provider-specific request fields


@dataclass
class Config:
    generator: RoleConfig
    executive: RoleConfig
    runs_dir: Path = field(default_factory=lambda: Path("runs"))

    @classmethod
    def from_env(cls, dotenv_path: str | Path | None = ".env") -> Config:
        if dotenv_path:
            load_dotenv(dotenv_path)
        return cls(
            generator=RoleConfig(
                base_url=os.environ["GEN_BASE_URL"],
                api_key=os.environ["GEN_API_KEY"],
                model=os.environ["GEN_MODEL"],
                extra_body=_json_env("GEN_EXTRA_BODY"),
            ),
            executive=RoleConfig(
                base_url=os.environ["EXEC_BASE_URL"],
                api_key=os.environ["EXEC_API_KEY"],
                model=os.environ["EXEC_MODEL"],
                extra_body=_json_env("EXEC_EXTRA_BODY"),
            ),
        )


def generator_role(model: str) -> RoleConfig:
    """Resolve a generator model name to its provider settings, so runs are reproducible
    from a command line instead of hand-exported environment variables."""
    if model.startswith("claude-"):
        return RoleConfig(
            base_url="https://api.anthropic.com/v1",
            api_key=os.environ["ANTHROPIC_API_KEY"],
            model=model,
            # Sonnet 5.x burns max_tokens on hidden reasoning unless told not to
            extra_body={"thinking": {"type": "between_tools"}} if "sonnet" in model else None,
        )
    if model.startswith("gemini-"):
        return RoleConfig(
            base_url="https://generativelanguage.googleapis.com/v1beta/openai",
            api_key=os.environ["GEMINI_API_KEY"],
            model=model,
        )
    if model.startswith("gpt-"):
        return RoleConfig(
            base_url="https://api.openai.com/v1",
            api_key=os.environ["OPENAI_API_KEY"],
            model=model,
        )
    raise ValueError(
        f"no provider mapping for generator model {model!r}; set GEN_* in .env instead"
    )
