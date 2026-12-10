import os
import sys
from pathlib import Path
from typing import List, Union, Optional, Sequence, Mapping

from AgentPrune.llm.format import Message
from AgentPrune.llm.llm import LLM
from AgentPrune.llm.llm_registry import LLMRegistry


EXPERIMENTS_ROOT = Path(__file__).resolve().parents[3]
if str(EXPERIMENTS_ROOT) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_ROOT))

from shared_utils.llm import LLMClient


LLM_CONFIG_DIR = EXPERIMENTS_ROOT / "shared_utils" / "llm_configs"
LLM_CONFIG_ALIASES = {
    "mock": LLM_CONFIG_DIR / "mock_llm.json",
    "mock_llm": LLM_CONFIG_DIR / "mock_llm.json",
    "vllm": LLM_CONFIG_DIR / "local_vllm_qwen32b_8003.json",
    "local_vllm_qwen32b_8003": LLM_CONFIG_DIR / "local_vllm_qwen32b_8003.json",
    "official": LLM_CONFIG_DIR / "official_openai.json",
    "official_openai": LLM_CONFIG_DIR / "official_openai.json",
    "private_pool": LLM_CONFIG_DIR / "private_pool_openai_compatible.json",
    "private_pool_openai_compatible": LLM_CONFIG_DIR / "private_pool_openai_compatible.json",
    "ollama": LLM_CONFIG_DIR / "local_ollama.json",
    "local_ollama": LLM_CONFIG_DIR / "local_ollama.json",
}


def _normalize_messages(messages: Union[str, Sequence[Union[Message, Mapping[str, str]]]]) -> list[dict[str, str]]:
    if isinstance(messages, str):
        return [{"role": "user", "content": messages}]

    normalized = []
    for message in messages:
        if isinstance(message, Mapping):
            role = str(message.get("role") or "user")
            content = str(message.get("content") or "")
        else:
            role = str(getattr(message, "role", "user"))
            content = str(getattr(message, "content", ""))
        normalized.append({"role": role, "content": content})
    return normalized


def _resolve_config_path(model_name: str | None) -> Path:
    env_config = os.getenv("AGENTPRUNE_LLM_CONFIG")
    if env_config:
        return Path(env_config).expanduser()

    if model_name:
        candidate = Path(model_name).expanduser()
        if candidate.suffix == ".json":
            return candidate
        if model_name in LLM_CONFIG_ALIASES:
            return LLM_CONFIG_ALIASES[model_name]

    valid = ", ".join(sorted(LLM_CONFIG_ALIASES))
    raise ValueError(
        "AgentPrune LLM config is not set. Set AGENTPRUNE_LLM_CONFIG to a "
        "shared_utils/llm_configs/*.json file, or pass --llm_name as one of: "
        f"{valid}"
    )


def _resolve_max_tokens(value: Optional[int]) -> Optional[int]:
    env_value = os.getenv("AGENTPRUNE_LLM_MAX_TOKENS")
    if env_value:
        cap = int(env_value)
        return min(value, cap) if value is not None else cap
    return value


@LLMRegistry.register('GPTChat')
class GPTChat(LLM):

    def __init__(self, model_name: str):
        self.requested_model_name = model_name
        config_path = _resolve_config_path(model_name)
        self.client = LLMClient.from_config(config_path)

    async def agen(
        self,
        messages: List[Message],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        num_comps: Optional[int] = None,
        ) -> Union[List[str], str]:

        if max_tokens is None:
            max_tokens = self.DEFAULT_MAX_TOKENS
        max_tokens = _resolve_max_tokens(max_tokens)
        if temperature is None:
            temperature = self.DEFAULT_TEMPERATURE
        if num_comps is None:
            num_comps = self.DEFUALT_NUM_COMPLETIONS
        if num_comps != 1:
            raise ValueError("AgentPrune unified LLM wrapper currently supports only one completion.")
        
        response = await self.client.agenerate(
            _normalize_messages(messages),
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return response.text
    
    def gen(
        self,
        messages: List[Message],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        num_comps: Optional[int] = None,
    ) -> Union[List[str], str]:
        if max_tokens is None:
            max_tokens = self.DEFAULT_MAX_TOKENS
        max_tokens = _resolve_max_tokens(max_tokens)
        if temperature is None:
            temperature = self.DEFAULT_TEMPERATURE
        if num_comps is None:
            num_comps = self.DEFUALT_NUM_COMPLETIONS
        if num_comps != 1:
            raise ValueError("AgentPrune unified LLM wrapper currently supports only one completion.")

        response = self.client.generate(
            _normalize_messages(messages),
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return response.text
