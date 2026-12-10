"""Small standard-library HTTP helpers used by LLM clients."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class HttpResult:
    status: int
    headers: Mapping[str, str]
    body: Any
    elapsed_seconds: float
    attempts: int = 1


class LLMHTTPError(RuntimeError):
    def __init__(self, message: str, result: HttpResult):
        super().__init__(message)
        self.result = result


class LLMTransportError(RuntimeError):
    """A request failed before an HTTP response after retry exhaustion."""

    def __init__(self, message: str, *, attempts: int, last_error: BaseException):
        super().__init__(message)
        self.attempts = attempts
        self.last_error = last_error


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

    request = urllib.request.Request(
        url,
        data=encoded_payload,
        headers=final_headers,
        method=method.upper(),
    )
    start = time.time()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8", errors="replace")
            body = json.loads(raw) if raw else {}
            return HttpResult(response.status, dict(response.headers), body, time.time() - start)
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            body = {"raw": raw}
        return HttpResult(exc.code, dict(exc.headers), body, time.time() - start)


def raise_for_status(result: HttpResult, context: str) -> None:
    if 200 <= result.status < 300:
        return
    raise LLMHTTPError(f"{context} failed with HTTP {result.status}: {result.body}", result)
