"""DALA backend backed by the repository-wide shared LLM client."""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional, Sequence

from dala.llm.base import LLMBackend, LLMResponse, Message
from shared_utils.llm import LLMClient


def _resolve_max_tokens(value: Optional[int]) -> Optional[int]:
    env_value = os.getenv("DALA_LLM_MAX_TOKENS")
    if env_value:
        cap = int(env_value)
        return min(value, cap) if value is not None else cap
    return value


class SharedLLMBackend(LLMBackend):
    """Bridge DALA's backend protocol to ``shared_utils.llm``.

    The shared client owns provider details: mock, local vLLM, official
    OpenAI, private OpenAI-compatible pools, and Ollama all use the same
    config file format.
    """

    name = "shared"

    def __init__(self, config_path: str | Path):
        if not config_path:
            raise ValueError("SharedLLMBackend requires config_path")
        self.config_path = str(Path(config_path).resolve())
        self.client = LLMClient.from_config(self.config_path)

    def generate(
        self,
        messages: Sequence[Message],
        *,
        max_tokens: int = 256,
        temperature: float = 0.7,
        stop: Optional[List[str]] = None,
    ) -> LLMResponse:
        shared_messages = [{"role": m.role, "content": m.content} for m in messages]
        max_tokens = _resolve_max_tokens(max_tokens)
        response = self.client.generate(
            shared_messages,
            max_tokens=max_tokens,
            temperature=temperature,
            stop=stop,
        )
        prompt_tokens = response.prompt_tokens
        completion_tokens = response.completion_tokens
        if prompt_tokens is None:
            prompt_tokens = sum(m.num_tokens() for m in messages)
        if completion_tokens is None:
            completion_tokens = max(1, len(response.text.split()))

        return LLMResponse(
            text=response.text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            meta={
                "backend": self.name,
                "config_path": self.config_path,
                "provider": response.provider,
                "model": response.model,
                "finish_reason": response.finish_reason,
                "usage": response.usage,
            },
        )
