"""Common types for the unified LLM interface."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence


Message = Mapping[str, str]


@dataclass(frozen=True)
class LLMResponse:
    text: str
    model: str
    provider: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    finish_reason: str | None = None
    usage_details: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)
    raw: Mapping[str, Any] = field(default_factory=dict)

    @property
    def usage(self) -> dict[str, Any]:
        usage: dict[str, Any] = {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }
        usage.update(dict(self.usage_details))
        return usage


def normalize_messages(messages: str | Sequence[Message]) -> list[dict[str, str]]:
    if isinstance(messages, str):
        return [{"role": "user", "content": messages}]

    normalized = []
    for message in messages:
        role = str(message.get("role") or "user")
        content = str(message.get("content") or "")
        normalized.append({"role": role, "content": content})
    return normalized
