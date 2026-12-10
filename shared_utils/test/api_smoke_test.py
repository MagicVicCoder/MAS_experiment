#!/usr/bin/env python3
"""Smoke test OpenAI-compatible APIs and local Ollama with JSON configs.

The script intentionally uses only the Python standard library so it can run in
minimal experiment environments.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from shared_utils.env import load_project_env


SECRET_FIELD_NAMES = {
    "api_key",
    "authorization",
    "x-api-key",
    "apikey",
    "token",
    "access_token",
    "refresh_token",
    "secret",
}


@dataclass
class HttpResult:
    status: int
    headers: Mapping[str, str]
    body: Any
    elapsed_seconds: float


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return normalize_config(data)


def normalize_config(data: dict[str, Any]) -> dict[str, Any]:
    """Accept both smoke-test configs and reusable LLM configs.

    Reusable configs keep stable experiment-facing fields under `client`,
    `model`, `generation_defaults`, and `smoke_test`. The smoke runner flattens
    those fields into the older test-only schema.
    """
    if "client" not in data and "generation_defaults" not in data and "smoke_test" not in data:
        return data

    client = dict(data.get("client") or {})
    model_cfg = data.get("model")
    if isinstance(model_cfg, dict):
        model_name = str(model_cfg.get("name") or "")
    else:
        model_name = str(model_cfg or "")
    endpoints = dict(data.get("endpoints") or {})
    defaults = dict(data.get("generation_defaults") or {})
    smoke = dict(data.get("smoke_test") or {})

    provider = str(data.get("provider") or client.get("provider") or "")
    if not provider and str(client.get("type") or "") == "ollama":
        provider = "ollama"
    elif not provider:
        provider = "openai_compatible"

    request_cfg = dict(defaults)
    request_cfg.update(dict(smoke.get("request") or {}))
    if "messages" in smoke:
        request_cfg["messages"] = smoke["messages"]
    if "temperature" in smoke:
        request_cfg["temperature"] = smoke["temperature"]
    if "max_tokens" in smoke:
        request_cfg["max_tokens"] = smoke["max_tokens"]
    if "stop" in smoke:
        request_cfg["stop"] = smoke["stop"]
    if "options" in smoke:
        request_cfg["options"] = smoke["options"]

    normalized: dict[str, Any] = {
        "name": data.get("name") or data.get("id") or "unnamed_config",
        "provider": provider,
        "base_url": client.get("base_url") or data.get("base_url"),
        "api_key": client.get("api_key", data.get("api_key", "")),
        "api_key_env": client.get("api_key_env", data.get("api_key_env", "")),
        "api_key_header": client.get("api_key_header", data.get("api_key_header", "Authorization")),
        "api_key_prefix": client.get("api_key_prefix", data.get("api_key_prefix", "Bearer")),
        "require_api_key": client.get("require_api_key", data.get("require_api_key", False)),
        "model": model_name,
        "models_path": endpoints.get("models", data.get("models_path", "/models")),
        "chat_path": endpoints.get("chat_completions", endpoints.get("chat", data.get("chat_path", "/chat/completions"))),
        "tags_path": endpoints.get("tags", data.get("tags_path", "/api/tags")),
        "check_models": smoke.get("check_models", data.get("check_models", True)),
        "timeout_seconds": client.get("timeout_seconds", data.get("timeout_seconds", 60)),
        "extra_headers": client.get("extra_headers", data.get("extra_headers", {})),
        "extra_body": client.get("extra_body", data.get("extra_body", {})),
        "request": request_cfg,
    }
    return normalized


def iter_config_paths(path: Path) -> list[Path]:
    if path.is_dir():
        return sorted(p for p in path.glob("*.json") if p.is_file())
    return [path]


def redact_value(key: str, value: Any) -> Any:
    if key.lower() in SECRET_FIELD_NAMES:
        if value:
            return "***REDACTED***"
    if isinstance(value, dict):
        return {k: redact_value(k, v) for k, v in value.items()}
    if isinstance(value, list):
        return [redact_value(key, item) for item in value]
    return value


def resolve_api_key(config: Mapping[str, Any]) -> str:
    explicit = str(config.get("api_key") or "")
    if explicit:
        return explicit
    env_name = str(config.get("api_key_env") or "")
    if env_name:
        return os.environ.get(env_name, "")
    return ""


def join_url(base_url: str, path: str) -> str:
    base = base_url.rstrip("/")
    suffix = path if path.startswith("/") else f"/{path}"
    return f"{base}{suffix}"


def request_json(
    method: str,
    url: str,
    *,
    headers: Mapping[str, str] | None = None,
    payload: Mapping[str, Any] | None = None,
    timeout: float = 60.0,
) -> HttpResult:
    encoded_payload = None
    final_headers = {"Content-Type": "application/json"}
    if headers:
        final_headers.update(headers)
    if payload is not None:
        encoded_payload = json.dumps(payload).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=encoded_payload,
        headers=final_headers,
        method=method.upper(),
    )
    start = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            elapsed = time.time() - start
            body = json.loads(raw) if raw else {}
            return HttpResult(resp.status, dict(resp.headers), body, elapsed)
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        elapsed = time.time() - start
        try:
            body = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            body = {"raw": raw}
        return HttpResult(exc.code, dict(exc.headers), body, elapsed)


def build_auth_headers(config: Mapping[str, Any], api_key: str) -> dict[str, str]:
    headers = dict(config.get("extra_headers") or {})
    if not api_key:
        return headers

    header_name = str(config.get("api_key_header") or "Authorization")
    prefix = str(config.get("api_key_prefix") or "Bearer").strip()
    headers[header_name] = f"{prefix} {api_key}" if prefix else api_key
    return headers


def print_section(title: str) -> None:
    print(f"\n=== {title} ===")


def summarize_models(body: Any, provider: str) -> str:
    if provider == "ollama":
        models = body.get("models", []) if isinstance(body, dict) else []
        names = [item.get("name") for item in models if isinstance(item, dict)]
    else:
        data = body.get("data", []) if isinstance(body, dict) else []
        names = [item.get("id") for item in data if isinstance(item, dict)]
    names = [name for name in names if name]
    if not names:
        return "no model names parsed"
    return ", ".join(names[:10]) + (" ..." if len(names) > 10 else "")


def extract_text_openai(body: Any) -> str:
    try:
        choice = body["choices"][0]
        message = choice.get("message") or {}
        return str(message.get("content") or choice.get("text") or "")
    except (KeyError, IndexError, TypeError):
        return ""


def extract_text_ollama(body: Any) -> str:
    if not isinstance(body, dict):
        return ""
    message = body.get("message") or {}
    if isinstance(message, dict):
        return str(message.get("content") or "")
    return str(body.get("response") or "")


def test_openai_compatible(config: Mapping[str, Any], show_response: bool) -> bool:
    base_url = str(config["base_url"])
    model = str(config["model"])
    timeout = float(config.get("timeout_seconds", 60))
    api_key = resolve_api_key(config)
    headers = build_auth_headers(config, api_key)
    ok = True

    if config.get("require_api_key", False) and not api_key:
        print("FAIL: api key is required but not provided")
        return False

    if config.get("check_models", True):
        models_url = join_url(base_url, str(config.get("models_path", "/models")))
        result = request_json("GET", models_url, headers=headers, timeout=timeout)
        if 200 <= result.status < 300:
            print(f"models: HTTP {result.status} in {result.elapsed_seconds:.2f}s; {summarize_models(result.body, 'openai')}")
        else:
            ok = False
            print(f"models: FAIL HTTP {result.status} in {result.elapsed_seconds:.2f}s")
            print(json.dumps(redact_value("body", result.body), ensure_ascii=False, indent=2)[:2000])

    request_cfg = dict(config.get("request") or {})
    messages = request_cfg.get("messages") or [
        {"role": "user", "content": "Reply with exactly: api smoke test ok"}
    ]
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,
        "max_tokens": int(request_cfg.get("max_tokens", 64)),
        "temperature": float(request_cfg.get("temperature", 0.0)),
    }
    if request_cfg.get("stop") is not None:
        payload["stop"] = request_cfg["stop"]
    payload.update(dict(config.get("extra_body") or {}))

    chat_url = join_url(base_url, str(config.get("chat_path", "/chat/completions")))
    result = request_json("POST", chat_url, headers=headers, payload=payload, timeout=timeout)
    if 200 <= result.status < 300:
        text = extract_text_openai(result.body)
        usage = result.body.get("usage") if isinstance(result.body, dict) else None
        print(f"chat: HTTP {result.status} in {result.elapsed_seconds:.2f}s")
        print(f"text: {text[:500] if text else '<empty>'}")
        if usage:
            print(f"usage: {json.dumps(usage, ensure_ascii=False)}")
        if show_response:
            print(json.dumps(redact_value("body", result.body), ensure_ascii=False, indent=2)[:4000])
    else:
        ok = False
        print(f"chat: FAIL HTTP {result.status} in {result.elapsed_seconds:.2f}s")
        print(json.dumps(redact_value("body", result.body), ensure_ascii=False, indent=2)[:4000])

    return ok


def test_ollama(config: Mapping[str, Any], show_response: bool) -> bool:
    base_url = str(config.get("base_url") or "http://127.0.0.1:11434")
    model = str(config["model"])
    timeout = float(config.get("timeout_seconds", 120))
    ok = True

    if config.get("check_models", True):
        tags_url = join_url(base_url, str(config.get("tags_path", "/api/tags")))
        result = request_json("GET", tags_url, timeout=timeout)
        if 200 <= result.status < 300:
            print(f"tags: HTTP {result.status} in {result.elapsed_seconds:.2f}s; {summarize_models(result.body, 'ollama')}")
        else:
            ok = False
            print(f"tags: FAIL HTTP {result.status} in {result.elapsed_seconds:.2f}s")
            print(json.dumps(redact_value("body", result.body), ensure_ascii=False, indent=2)[:2000])

    request_cfg = dict(config.get("request") or {})
    messages = request_cfg.get("messages") or [
        {"role": "user", "content": "Reply with exactly: api smoke test ok"}
    ]
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": dict(request_cfg.get("options") or {}),
    }
    if "temperature" in request_cfg:
        payload["options"]["temperature"] = float(request_cfg["temperature"])
    if "max_tokens" in request_cfg:
        payload["options"]["num_predict"] = int(request_cfg["max_tokens"])
    payload.update(dict(config.get("extra_body") or {}))

    chat_url = join_url(base_url, str(config.get("chat_path", "/api/chat")))
    result = request_json("POST", chat_url, payload=payload, timeout=timeout)
    if 200 <= result.status < 300:
        text = extract_text_ollama(result.body)
        print(f"chat: HTTP {result.status} in {result.elapsed_seconds:.2f}s")
        print(f"text: {text[:500] if text else '<empty>'}")
        if show_response:
            print(json.dumps(redact_value("body", result.body), ensure_ascii=False, indent=2)[:4000])
    else:
        ok = False
        print(f"chat: FAIL HTTP {result.status} in {result.elapsed_seconds:.2f}s")
        print(json.dumps(redact_value("body", result.body), ensure_ascii=False, indent=2)[:4000])

    return ok


def run_config(path: Path, show_response: bool, dry_run: bool) -> bool:
    config = load_json(path)
    provider = str(config.get("provider") or "").lower()
    print_section(f"{config.get('name', path.stem)} [{provider}]")

    if dry_run:
        safe_config = redact_value("config", config)
        print(json.dumps(safe_config, ensure_ascii=False, indent=2))
        return True

    if provider in {"openai_compatible", "openai", "private_pool", "vllm"}:
        return test_openai_compatible(config, show_response)
    if provider == "ollama":
        return test_ollama(config, show_response)

    print(f"FAIL: unsupported provider {provider!r}")
    return False


def main() -> int:
    load_project_env()
    parser = argparse.ArgumentParser(description="Run API smoke tests from JSON config files.")
    parser.add_argument("config", type=Path, help="A JSON config file or a directory containing JSON configs.")
    parser.add_argument("--show-response", action="store_true", help="Print redacted raw response JSON.")
    parser.add_argument("--dry-run", action="store_true", help="Print redacted config without sending requests.")
    args = parser.parse_args()

    paths = iter_config_paths(args.config)
    if not paths:
        print(f"No JSON config files found under {args.config}", file=sys.stderr)
        return 2

    failures = 0
    for path in paths:
        try:
            if not run_config(path, args.show_response, args.dry_run):
                failures += 1
        except Exception as exc:  # noqa: BLE001 - top-level smoke test should report all configs.
            failures += 1
            print_section(path.name)
            print(f"FAIL: {type(exc).__name__}: {exc}")

    print_section("summary")
    if failures:
        print(f"failed: {failures}/{len(paths)}")
        return 1
    print(f"passed: {len(paths)}/{len(paths)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
