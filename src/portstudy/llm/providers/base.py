"""LLM provider interface shared by the stub and API adapters."""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any, Literal

from portstudy.config import LlmSettings
from portstudy.llm.prompts import AssembledPrompt

BatchState = Literal["pending", "running", "done", "failed", "expired"]


@dataclass(frozen=True)
class BatchItem:
    """One stock-level call. `custom_id` is stable across runs: model__config__week__ticker."""

    custom_id: str
    model: str
    config_id: str
    week_id: str
    ticker: str
    prompt: AssembledPrompt


@dataclass
class RawResult:
    custom_id: str
    text: str
    tokens_in: int = 0
    tokens_out: int = 0
    tokens_cached: int = 0
    latency_s: float = 0.0
    model_version: str = ""
    error: str | None = None
    stop_reason: str | None = None  # "max_tokens" marks a truncated answer
    from_cache: bool = False
    reasoning_text: str | None = None
    endpoint: str = ""
    send_seed: bool | None = None
    json_mode: bool | None = None
    tokens_reasoning: int = 0
    finish_reason: str | None = None
    usage: dict[str, Any] | None = None
    deployment_id: str = ""
    gateway_version: str = ""
    gateway_headers: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "custom_id": self.custom_id,
            "text": self.text,
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "tokens_cached": self.tokens_cached,
            "latency_s": self.latency_s,
            "model_version": self.model_version,
            "error": self.error,
            "stop_reason": self.stop_reason,
            "reasoning_text": self.reasoning_text,
            "endpoint": self.endpoint,
            "send_seed": self.send_seed,
            "json_mode": self.json_mode,
            "tokens_reasoning": self.tokens_reasoning,
            "finish_reason": self.finish_reason,
            "usage": self.usage,
            "deployment_id": self.deployment_id,
            "gateway_version": self.gateway_version,
            "gateway_headers": dict(self.gateway_headers),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RawResult:
        return cls(
            custom_id=str(d["custom_id"]),
            text=str(d.get("text", "")),
            tokens_in=int(d.get("tokens_in", 0)),
            tokens_out=int(d.get("tokens_out", 0)),
            tokens_cached=int(d.get("tokens_cached", 0)),
            latency_s=float(d.get("latency_s", 0.0)),
            model_version=str(d.get("model_version", "")),
            error=d.get("error"),
            stop_reason=d.get("stop_reason"),
            reasoning_text=d.get("reasoning_text"),
            endpoint=str(d.get("endpoint", "")),
            send_seed=d.get("send_seed"),
            json_mode=d.get("json_mode"),
            tokens_reasoning=int(d.get("tokens_reasoning", 0)),
            finish_reason=d.get("finish_reason"),
            usage=d.get("usage"),
            deployment_id=str(d.get("deployment_id", "")),
            gateway_version=str(d.get("gateway_version", "")),
            gateway_headers=dict(d.get("gateway_headers", {})),
        )


@dataclass
class BatchHandle:
    provider: str
    batch_id: str
    model: str
    config_id: str
    week_id: str
    custom_ids: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "batch_id": self.batch_id,
            "model": self.model,
            "config_id": self.config_id,
            "week_id": self.week_id,
            "custom_ids": list(self.custom_ids),
            "extra": dict(self.extra),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> BatchHandle:
        return cls(
            provider=str(d["provider"]),
            batch_id=str(d["batch_id"]),
            model=str(d["model"]),
            config_id=str(d["config_id"]),
            week_id=str(d["week_id"]),
            custom_ids=[str(x) for x in d.get("custom_ids", [])],
            extra=dict(d.get("extra", {})),
        )


@dataclass
class BatchStatus:
    state: BatchState
    n_total: int = 0
    n_done: int = 0
    n_failed: int = 0
    message: str = ""


class LlmProviderError(RuntimeError):
    """Raised for transport failures, timeouts, and provider-side errors.

    `retryable`: the runner may queue the task again. `model_wide`: the failure applies to the
    whole model (authentication, budget), so the runner stops submitting its requests.
    """

    retryable = True
    model_wide = False


class LlmConnectionError(LlmProviderError):
    """The endpoint could not be reached (for example the GSU VPN dropped). The runner pauses
    and retries these within `llm.network_outage_tolerance_minutes` without using up the
    request's retry count."""


class LlmCallCutoff(LlmProviderError):
    """The lock cutoff passed before the request was sent; the request stays unrecorded."""

    retryable = False


class LlmProvider(abc.ABC):
    """One stock per call. Providers never write to prompts/ and never enable tools."""

    model_id: str
    supports_batch: bool = False

    @abc.abstractmethod
    def complete(self, item: BatchItem, settings: LlmSettings) -> RawResult:
        """Synchronous completion for one stock."""

    def submit_batch(self, items: list[BatchItem], settings: LlmSettings) -> BatchHandle:
        raise NotImplementedError(f"{self.model_id} does not support batches")

    def poll_batch(self, handle: BatchHandle) -> BatchStatus:
        raise NotImplementedError(f"{self.model_id} does not support batches")

    def collect_batch(self, handle: BatchHandle) -> list[RawResult]:
        raise NotImplementedError(f"{self.model_id} does not support batches")


def make_custom_id(model: str, config_id: str, week_id: str, ticker: str) -> str:
    # Anthropic batch custom_ids must match ^[a-zA-Z0-9_-]{1,64}$; model ids like
    # "claude-haiku-5.5" and tickers like "BRK.B" carry dots, so sanitize each segment.
    def clean(s: str) -> str:
        return "".join(
            c if (c.isascii() and (c.isalnum() or c in "_-")) else "_" for c in s
        )

    return "__".join(clean(s) for s in (model, config_id, week_id, ticker))


def split_custom_id(custom_id: str) -> tuple[str, str, str, str]:
    model, config_id, week_id, ticker = custom_id.split("__", 3)
    return model, config_id, week_id, ticker
