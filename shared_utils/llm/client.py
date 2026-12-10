"""Unified LLM client implementations."""

from __future__ import annotations

import asyncio
import fnmatch
import http.client
import json
import os
import random
import re
import socket
import ssl
import threading
import time
import urllib.error
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from shared_utils.llm.config import LLMConfig, load_llm_config
from shared_utils.llm.http import (
    LLMHTTPError,
    LLMTransportError,
    join_url,
    raise_for_status,
    request_json,
)
from shared_utils.llm.types import LLMResponse, Message, normalize_messages


_TRACE_WRITE_LOCK = threading.Lock()
_CONCURRENCY_LOCK = threading.Lock()
_CONCURRENCY_LIMITERS: dict[tuple[str, str, str, int], threading.BoundedSemaphore] = {}
_AUDIT_RESPONSE_HEADERS = {
    "x-request-id",
    "openai-processing-ms",
    "x-ratelimit-limit-requests",
    "x-ratelimit-limit-tokens",
    "x-ratelimit-remaining-requests",
    "x-ratelimit-remaining-tokens",
    "x-ratelimit-reset-requests",
    "x-ratelimit-reset-tokens",
}


class LLMClient:
    """Provider-neutral LLM client.

    First target is a small stable surface for existing experiment repos:
    `generate()` for sync code and `agenerate()` for async code.
    """

    def __init__(self, config: LLMConfig):
        self.config = config

    @classmethod
    def from_config(cls, path: str | Path) -> "LLMClient":
        return cls(load_llm_config(path))

    def generate(
        self,
        messages: str | Sequence[Message],
        *,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        stop: Any | None = None,
        stream: bool | None = None,
        extra_body: Mapping[str, Any] | None = None,
    ) -> LLMResponse:
        if self.config.raw.get("enforce_generation_defaults"):
            generation = self.config.generation_defaults
            temperature = generation["temperature"]
            max_tokens = generation["max_tokens"]
            if model is not None and model != self.config.model:
                raise ValueError("Model override conflicts with fixed experiment backbone")
            extra_body = dict(extra_body or {})
            for key in ("temperature", "max_tokens", "top_p"):
                if key in generation: extra_body[key] = generation[key]
        started = time.perf_counter()
        try:
            with _request_slot(self.config):
                response = self._generate(
                    messages,
                    model=model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    stop=stop,
                    stream=stream,
                    extra_body=extra_body,
                )
        except Exception as exc:
            latency_ms = (time.perf_counter() - started) * 1000
            self._record_trace_error(exc, latency_ms=latency_ms)
            raise
        latency_ms = (time.perf_counter() - started) * 1000
        self._record_trace_response(response, latency_ms=latency_ms)
        return response

    def _generate(
        self,
        messages: str | Sequence[Message],
        *,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        stop: Any | None = None,
        stream: bool | None = None,
        extra_body: Mapping[str, Any] | None = None,
    ) -> LLMResponse:
        provider = self.config.provider
        if provider == "openai_compatible":
            return self._generate_openai_compatible(
                messages,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                stop=stop,
                stream=stream,
                extra_body=extra_body,
            )
        if provider == "ollama":
            return self._generate_ollama(
                messages,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                stop=stop,
                stream=stream,
                extra_body=extra_body,
            )
        if provider == "mock":
            return self._generate_mock(messages, model=model)
        raise ValueError(f"Unsupported LLM provider: {provider!r}")

    async def agenerate(
        self,
        messages: str | Sequence[Message],
        *,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        stop: Any | None = None,
        stream: bool | None = None,
        extra_body: Mapping[str, Any] | None = None,
    ) -> LLMResponse:
        return await asyncio.to_thread(
            self.generate,
            messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            stop=stop,
            stream=stream,
            extra_body=extra_body,
        )

    def _generate_openai_compatible(
        self,
        messages: str | Sequence[Message],
        *,
        model: str | None,
        temperature: float | None,
        max_tokens: int | None,
        stop: Any | None,
        stream: bool | None,
        extra_body: Mapping[str, Any] | None,
    ) -> LLMResponse:
        cfg = self.config
        generation = cfg.generation_defaults
        normalized_messages = normalize_messages(messages)
        payload: dict[str, Any] = {
            "model": model or cfg.model,
            "messages": normalized_messages,
            "stream": bool(stream if stream is not None else generation.get("stream", False)),
            "temperature": float(temperature if temperature is not None else generation.get("temperature", 0.0)),
            "max_tokens": int(max_tokens if max_tokens is not None else generation.get("max_tokens", 512)),
        }
        if "top_p" in generation:
            payload["top_p"] = generation["top_p"]
        resolved_stop = stop if stop is not None else generation.get("stop")
        if resolved_stop is not None:
            payload["stop"] = resolved_stop
        payload.update(dict(cfg.extra_body))
        if extra_body:
            payload.update(dict(extra_body))

        response = self._request_with_retries(
            "POST",
            join_url(cfg.base_url, cfg.endpoints.get("chat_completions", "/chat/completions")),
            headers=self._auth_headers(),
            payload=payload,
        )
        raise_for_status(response, "chat completion")
        body = response.body
        choice = body["choices"][0]
        message = choice.get("message") or {}
        text = str(message.get("content") or choice.get("text") or "")
        usage = body.get("usage") or {}
        usage_details = {
            key: dict(value)
            for key in ("prompt_tokens_details", "completion_tokens_details")
            if isinstance((value := usage.get(key)), Mapping)
        }
        return LLMResponse(
            text=text,
            model=str(body.get("model") or payload["model"]),
            provider=cfg.provider,
            prompt_tokens=_optional_int(usage.get("prompt_tokens")),
            completion_tokens=_optional_int(usage.get("completion_tokens")),
            total_tokens=_optional_int(usage.get("total_tokens")),
            finish_reason=choice.get("finish_reason"),
            usage_details=usage_details,
            metadata={
                "requested_model": str(payload["model"]),
                "response_id": body.get("id"),
                "created": body.get("created"),
                "service_tier": body.get("service_tier"),
                "system_fingerprint": body.get("system_fingerprint"),
                "http_status": response.status,
                "http_attempts": response.attempts,
                "response_headers": _audit_response_headers(response.headers),
                "request_parameters": _request_parameters(payload),
                "request_message_count": len(normalized_messages),
                "request_characters": sum(len(item["content"]) for item in normalized_messages),
                "response_characters": len(text),
            },
            raw=body,
        )

    def _generate_ollama(
        self,
        messages: str | Sequence[Message],
        *,
        model: str | None,
        temperature: float | None,
        max_tokens: int | None,
        stop: Any | None,
        stream: bool | None,
        extra_body: Mapping[str, Any] | None,
    ) -> LLMResponse:
        cfg = self.config
        generation = cfg.generation_defaults
        options = dict(generation.get("options") or {})
        resolved_temperature = temperature if temperature is not None else generation.get("temperature")
        if resolved_temperature is not None:
            options["temperature"] = float(resolved_temperature)
        resolved_max_tokens = max_tokens if max_tokens is not None else generation.get("max_tokens")
        if resolved_max_tokens is not None:
            options["num_predict"] = int(resolved_max_tokens)
        resolved_stop = stop if stop is not None else generation.get("stop")
        if resolved_stop is not None:
            options["stop"] = resolved_stop

        normalized_messages = normalize_messages(messages)
        payload: dict[str, Any] = {
            "model": model or cfg.model,
            "messages": normalized_messages,
            "stream": bool(stream if stream is not None else generation.get("stream", False)),
            "options": options,
        }
        payload.update(dict(cfg.extra_body))
        if extra_body:
            payload.update(dict(extra_body))

        response = self._request_with_retries(
            "POST",
            join_url(cfg.base_url, cfg.endpoints.get("chat", "/api/chat")),
            payload=payload,
        )
        raise_for_status(response, "ollama chat")
        body = response.body
        message = body.get("message") or {}
        text = str(message.get("content") or body.get("response") or "")
        prompt_tokens = _optional_int(body.get("prompt_eval_count"))
        completion_tokens = _optional_int(body.get("eval_count"))
        total_tokens = None
        if prompt_tokens is not None or completion_tokens is not None:
            total_tokens = (prompt_tokens or 0) + (completion_tokens or 0)
        return LLMResponse(
            text=text,
            model=str(body.get("model") or payload["model"]),
            provider=cfg.provider,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            finish_reason=str(body.get("done_reason") or "") or None,
            metadata={
                "requested_model": str(payload["model"]),
                "http_status": response.status,
                "http_attempts": response.attempts,
                "request_parameters": _request_parameters(payload),
                "request_message_count": len(normalized_messages),
                "request_characters": sum(len(item["content"]) for item in normalized_messages),
                "response_characters": len(text),
            },
            raw=body,
        )

    def _generate_mock(self, messages: str | Sequence[Message], *, model: str | None) -> LLMResponse:
        cfg = self.config
        generation = cfg.generation_defaults
        normalized = normalize_messages(messages)
        response_text = str(generation.get("response_text") or "mock llm response")
        echo_last_user = bool(generation.get("echo_last_user", False))
        if echo_last_user:
            last_user = next((m["content"] for m in reversed(normalized) if m["role"] == "user"), "")
            response_text = f"{response_text}: {last_user}" if last_user else response_text
        prompt_tokens = _estimate_tokens(" ".join(m["content"] for m in normalized))
        completion_tokens = _estimate_tokens(response_text)
        raw = {
            "mock": True,
            "messages": normalized,
            "response_text": response_text,
        }
        return LLMResponse(
            text=response_text,
            model=model or cfg.model or "mock",
            provider=cfg.provider,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            finish_reason="stop",
            metadata={
                "requested_model": model or cfg.model or "mock",
                "http_status": None,
                "http_attempts": 0,
                "request_message_count": len(normalized),
                "request_characters": sum(len(item["content"]) for item in normalized),
                "response_characters": len(response_text),
            },
            raw=raw,
        )

    def _request_with_retries(
        self,
        method: str,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        payload: Mapping[str, Any] | None = None,
    ):
        attempts = max(1, self.config.max_retries + 1)
        last_response = None
        for attempt in range(attempts):
            try:
                response = request_json(
                    method,
                    url,
                    headers=headers,
                    payload=payload,
                    timeout=self.config.timeout_seconds,
                )
            except Exception as exc:
                if not _is_retryable_transport_error(exc):
                    raise
                if attempt >= attempts - 1:
                    raise LLMTransportError(
                        (
                            f"request failed after {attempts} attempts: "
                            f"{type(exc).__name__}: {exc}"
                        ),
                        attempts=attempts,
                        last_error=exc,
                    ) from exc
                time.sleep(_retry_delay_seconds(self.config, attempt))
                continue
            response = replace(response, attempts=attempt + 1)
            if response.status < 500 and response.status != 429:
                return response
            last_response = response
            if attempt < attempts - 1:
                time.sleep(_retry_delay_seconds(self.config, attempt, response.headers))
        return last_response

    def _auth_headers(self) -> dict[str, str]:
        cfg = self.config
        headers = dict(cfg.extra_headers)
        key = cfg.api_key or (os.environ.get(cfg.api_key_env, "") if cfg.api_key_env else "")
        if cfg.require_api_key and not key:
            raise ValueError(f"{cfg.name} requires an API key")
        if key:
            prefix = cfg.api_key_prefix.strip()
            headers[cfg.api_key_header] = f"{prefix} {key}" if prefix else key
        return headers

    def _record_trace_response(self, response: LLMResponse, *, latency_ms: float) -> None:
        cost = _calculate_api_cost(self.config, response)
        prompt_details = _mapping(response.usage_details.get("prompt_tokens_details"))
        completion_details = _mapping(response.usage_details.get("completion_tokens_details"))
        metadata = dict(response.metadata)
        self._append_trace(
            {
                "timestamp": _utc_now_iso(),
                "provider": response.provider,
                "model": response.model,
                "prompt_tokens": response.prompt_tokens,
                "completion_tokens": response.completion_tokens,
                "total_tokens": response.total_tokens,
                "cached_input_tokens": _optional_int(prompt_details.get("cached_tokens")),
                "cache_write_input_tokens": _optional_int(prompt_details.get("cache_write_tokens")),
                "audio_input_tokens": _optional_int(prompt_details.get("audio_tokens")),
                "reasoning_tokens": _optional_int(completion_details.get("reasoning_tokens")),
                "audio_output_tokens": _optional_int(completion_details.get("audio_tokens")),
                "accepted_prediction_tokens": _optional_int(
                    completion_details.get("accepted_prediction_tokens")
                ),
                "rejected_prediction_tokens": _optional_int(
                    completion_details.get("rejected_prediction_tokens")
                ),
                "latency_ms": round(latency_ms, 3),
                **cost,
                "finish_reason": response.finish_reason,
                "requested_model": metadata.get("requested_model"),
                "response_id": metadata.get("response_id"),
                "request_id": _mapping(metadata.get("response_headers")).get("x-request-id"),
                "created": metadata.get("created"),
                "service_tier": metadata.get("service_tier"),
                "system_fingerprint": metadata.get("system_fingerprint"),
                "http_status": metadata.get("http_status"),
                "http_attempts": metadata.get("http_attempts"),
                "response_headers": metadata.get("response_headers") or {},
                "request_parameters": metadata.get("request_parameters") or {},
                "request_message_count": metadata.get("request_message_count"),
                "request_characters": metadata.get("request_characters"),
                "response_characters": metadata.get("response_characters"),
                "usage_raw": response.usage,
                "error": None,
            }
        )

    def _record_trace_error(self, exc: Exception, *, latency_ms: float) -> None:
        result = exc.result if isinstance(exc, LLMHTTPError) else None
        transport_error = exc.last_error if isinstance(exc, LLMTransportError) else None
        error_body = result.body if result is not None and isinstance(result.body, Mapping) else {}
        error_detail = error_body.get("error") if isinstance(error_body, Mapping) else {}
        error_detail = error_detail if isinstance(error_detail, Mapping) else {}
        response_headers = _audit_response_headers(result.headers) if result is not None else {}
        self._append_trace(
            {
                "timestamp": _utc_now_iso(),
                "provider": self.config.provider,
                "model": self.config.model,
                "prompt_tokens": None,
                "completion_tokens": None,
                "total_tokens": None,
                "latency_ms": round(latency_ms, 3),
                "api_cost_usd": None,
                "pricing_status": "request_failed",
                "finish_reason": None,
                "request_id": response_headers.get("x-request-id"),
                "http_status": result.status if result is not None else None,
                "http_attempts": (
                    result.attempts
                    if result is not None
                    else (exc.attempts if isinstance(exc, LLMTransportError) else None)
                ),
                "response_headers": response_headers,
                "error_type": error_detail.get("type") or (
                    type(transport_error).__name__ if transport_error is not None else None
                ),
                "error_code": error_detail.get("code"),
                "error_param": error_detail.get("param"),
                "error": _redact_sensitive_text(f"{type(exc).__name__}: {exc}"),
            }
        )

    def _append_trace(self, payload: Mapping[str, Any]) -> None:
        trace_path = os.environ.get("SHARED_LLM_TRACE_JSONL")
        if not trace_path:
            return
        path = Path(trace_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        encoded = (json.dumps(dict(payload), ensure_ascii=False) + "\n").encode("utf-8")
        with _TRACE_WRITE_LOCK:
            descriptor = os.open(path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)
            try:
                offset = 0
                while offset < len(encoded):
                    offset += os.write(descriptor, encoded[offset:])
                os.fsync(descriptor)
            finally:
                os.close(descriptor)


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _estimate_tokens(text: str) -> int:
    return max(1, len(text.split()))


def _utc_now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _calculate_api_cost(config: LLMConfig, response: LLMResponse) -> dict[str, Any]:
    """Estimate text-token cost from the API-returned usage and model id.

    Pricing is configuration data because provider prices change independently
    of this client. Unknown response models intentionally remain unpriced.
    """
    pricing = config.raw.get("pricing") or config.raw.get("cost")
    rate, matched_pattern = _resolve_model_pricing(pricing, response.model)
    base = {
        "api_cost_usd": None,
        "api_input_cost_usd": None,
        "api_cached_input_cost_usd": None,
        "api_cache_write_cost_usd": None,
        "api_output_cost_usd": None,
        "pricing_status": None,
        "pricing_model_pattern": matched_pattern,
        "pricing_source": pricing.get("source") if isinstance(pricing, Mapping) else None,
        "pricing_effective_date": (
            pricing.get("effective_date") if isinstance(pricing, Mapping) else None
        ),
    }
    if config.provider in {"mock", "ollama"} or _is_local_url(config.base_url):
        return {
            **base,
            "api_cost_usd": 0.0,
            "api_input_cost_usd": 0.0,
            "api_cached_input_cost_usd": 0.0,
            "api_cache_write_cost_usd": 0.0,
            "api_output_cost_usd": 0.0,
            "pricing_status": "local_no_charge",
        }
    if rate is None:
        return {**base, "pricing_status": "unmatched_response_model" if pricing else "missing_pricing"}
    if response.prompt_tokens is None and response.completion_tokens is None:
        return {**base, "pricing_status": "missing_usage"}

    input_rate = _rate(rate, "input_usd_per_1m_tokens", "prompt_usd_per_1m_tokens")
    output_rate = _rate(rate, "output_usd_per_1m_tokens", "completion_usd_per_1m_tokens")
    cached_rate = _rate(rate, "cached_input_usd_per_1m_tokens")
    cache_write_rate = _rate(rate, "cache_write_input_usd_per_1m_tokens")
    if input_rate is None and output_rate is None:
        return {**base, "pricing_status": "invalid_pricing"}

    prompt_tokens = max(response.prompt_tokens or 0, 0)
    completion_tokens = max(response.completion_tokens or 0, 0)
    prompt_details = _mapping(response.usage_details.get("prompt_tokens_details"))
    cached_tokens = min(max(_optional_int(prompt_details.get("cached_tokens")) or 0, 0), prompt_tokens)
    cache_write_tokens = min(
        max(_optional_int(prompt_details.get("cache_write_tokens")) or 0, 0),
        max(prompt_tokens - cached_tokens, 0),
    )
    regular_input_tokens = max(prompt_tokens - cached_tokens - cache_write_tokens, 0)

    resolved_input_rate = input_rate or 0.0
    input_cost = regular_input_tokens / 1_000_000 * resolved_input_rate
    cached_cost = cached_tokens / 1_000_000 * (
        cached_rate if cached_rate is not None else resolved_input_rate
    )
    cache_write_cost = cache_write_tokens / 1_000_000 * (
        cache_write_rate if cache_write_rate is not None else resolved_input_rate
    )
    output_cost = completion_tokens / 1_000_000 * (output_rate or 0.0)
    total = input_cost + cached_cost + cache_write_cost + output_cost
    return {
        **base,
        "api_cost_usd": round(total, 10),
        "api_input_cost_usd": round(input_cost, 10),
        "api_cached_input_cost_usd": round(cached_cost, 10),
        "api_cache_write_cost_usd": round(cache_write_cost, 10),
        "api_output_cost_usd": round(output_cost, 10),
        "pricing_status": "estimated_from_config",
    }


def _resolve_model_pricing(
    pricing: Any,
    response_model: str,
) -> tuple[Mapping[str, Any] | None, str | None]:
    if not isinstance(pricing, Mapping):
        return None, None
    models = pricing.get("models")
    if isinstance(models, Mapping):
        exact = models.get(response_model)
        if isinstance(exact, Mapping):
            return exact, response_model
        for pattern, value in models.items():
            if "*" in str(pattern) and fnmatch.fnmatchcase(response_model, str(pattern)):
                if isinstance(value, Mapping):
                    return value, str(pattern)
        return None, None
    # Backward-compatible single-model pricing.
    return pricing, None


def _rate(rate: Mapping[str, Any], *keys: str) -> float | None:
    for key in keys:
        value = _optional_float(rate.get(key))
        if value is not None:
            return value
    return None


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _is_local_url(url: str) -> bool:
    return "127.0.0.1" in url or "localhost" in url or "0.0.0.0" in url


def _mapping(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _audit_response_headers(headers: Mapping[str, Any]) -> dict[str, str]:
    lowered = {str(key).lower(): str(value) for key, value in headers.items()}
    return {key: lowered[key] for key in sorted(_AUDIT_RESPONSE_HEADERS) if key in lowered}


def _request_parameters(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Keep generation settings but never persist prompt/message content."""
    return {key: value for key, value in payload.items() if key != "messages"}


def _redact_sensitive_text(value: Any) -> str:
    text = str(value)
    text = re.sub(r"(?i)(authorization\s*[:=]\s*bearer\s+)[^\s,;}]+", r"\1[REDACTED]", text)
    return re.sub(r"\bsk-[A-Za-z0-9_-]{8,}\b", "[REDACTED_OPENAI_KEY]", text)


def _request_slot(config: LLMConfig):
    """Return a process-wide limiter shared by equivalent client instances."""
    limit = max(int(config.max_concurrency), 0)
    if limit == 0:
        return nullcontext()
    key = (config.provider, config.base_url, config.name, limit)
    with _CONCURRENCY_LOCK:
        limiter = _CONCURRENCY_LIMITERS.get(key)
        if limiter is None:
            limiter = threading.BoundedSemaphore(limit)
            _CONCURRENCY_LIMITERS[key] = limiter
    return limiter


def _is_retryable_transport_error(exc: BaseException) -> bool:
    """Classify failures that happened before a usable HTTP response existed."""
    if isinstance(exc, ssl.SSLCertVerificationError):
        return False
    if isinstance(exc, urllib.error.URLError):
        reason = exc.reason
        if isinstance(reason, ssl.SSLCertVerificationError):
            return False
        return True
    if isinstance(exc, ssl.SSLError):
        return isinstance(exc, ssl.SSLEOFError)
    return isinstance(
        exc,
        (
            http.client.RemoteDisconnected,
            ConnectionError,
            TimeoutError,
            socket.timeout,
            OSError,
        ),
    )


def _retry_delay_seconds(
    config: LLMConfig,
    attempt: int,
    headers: Mapping[str, Any] | None = None,
) -> float:
    base = max(float(config.retry_backoff_seconds), 0.0)
    maximum = max(float(config.retry_max_backoff_seconds), base)
    delay = min(base * (2**attempt), maximum)
    if headers:
        lowered = {str(key).lower(): value for key, value in headers.items()}
        retry_after = _optional_float(lowered.get("retry-after"))
        if retry_after is not None:
            delay = min(max(delay, retry_after), maximum)
    jitter = max(float(config.retry_jitter_seconds), 0.0)
    return delay + (random.uniform(0.0, jitter) if jitter else 0.0)
