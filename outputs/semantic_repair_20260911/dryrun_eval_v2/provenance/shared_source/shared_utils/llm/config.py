"""Config loading for reusable LLM provider files."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from shared_utils.env import load_project_env


@dataclass(frozen=True)
class LLMConfig:
    name: str
    provider: str
    base_url: str
    model: str
    api_key: str = ""
    api_key_env: str = ""
    api_key_header: str = "Authorization"
    api_key_prefix: str = "Bearer"
    require_api_key: bool = False
    timeout_seconds: float = 60.0
    max_retries: int = 0
    retry_backoff_seconds: float = 1.0
    retry_max_backoff_seconds: float = 30.0
    retry_jitter_seconds: float = 0.5
    max_concurrency: int = 0
    extra_headers: Mapping[str, str] = field(default_factory=dict)
    extra_body: Mapping[str, Any] = field(default_factory=dict)
    endpoints: Mapping[str, str] = field(default_factory=dict)
    generation_defaults: Mapping[str, Any] = field(default_factory=dict)
    experiment_defaults: Mapping[str, Any] = field(default_factory=dict)
    raw: Mapping[str, Any] = field(default_factory=dict)


def load_llm_config(path: str | Path) -> LLMConfig:
    load_project_env()
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{config_path} must contain a JSON object")
    return parse_llm_config(data)


def parse_llm_config(data: Mapping[str, Any]) -> LLMConfig:
    client = dict(data.get("client") or {})
    experiment_defaults = dict(data.get("experiment_defaults") or {})
    model_cfg = data.get("model")
    if isinstance(model_cfg, Mapping):
        model_name = str(model_cfg.get("name") or "")
    else:
        model_name = str(model_cfg or data.get("model_name") or "")

    provider = str(data.get("provider") or client.get("type") or "").lower()
    if provider in {"openai", "private_pool", "vllm"}:
        provider = "openai_compatible"
    if not provider:
        provider = "openai_compatible"

    return LLMConfig(
        name=str(data.get("name") or data.get("id") or "unnamed_llm"),
        provider=provider,
        base_url=str(client.get("base_url") or data.get("base_url") or ""),
        model=model_name,
        api_key=str(client.get("api_key") or data.get("api_key") or ""),
        api_key_env=str(client.get("api_key_env") or data.get("api_key_env") or ""),
        api_key_header=str(client.get("api_key_header") or data.get("api_key_header") or "Authorization"),
        api_key_prefix=str(client.get("api_key_prefix") if client.get("api_key_prefix") is not None else data.get("api_key_prefix", "Bearer")),
        require_api_key=bool(client.get("require_api_key", data.get("require_api_key", False))),
        timeout_seconds=float(client.get("timeout_seconds", data.get("timeout_seconds", 60))),
        max_retries=int(client.get("max_retries", data.get("max_retries", 0))),
        retry_backoff_seconds=float(client.get("retry_backoff_seconds", data.get("retry_backoff_seconds", 1))),
        retry_max_backoff_seconds=float(
            client.get("retry_max_backoff_seconds", data.get("retry_max_backoff_seconds", 30))
        ),
        retry_jitter_seconds=float(
            client.get("retry_jitter_seconds", data.get("retry_jitter_seconds", 0.5))
        ),
        max_concurrency=int(
            client.get(
                "max_concurrency",
                experiment_defaults.get("max_concurrency", data.get("max_concurrency", 0)),
            )
        ),
        extra_headers=dict(client.get("extra_headers") or data.get("extra_headers") or {}),
        extra_body=dict(client.get("extra_body") or data.get("extra_body") or {}),
        endpoints=dict(data.get("endpoints") or {}),
        generation_defaults=dict(data.get("generation_defaults") or {}),
        experiment_defaults=experiment_defaults,
        raw=dict(data),
    )
