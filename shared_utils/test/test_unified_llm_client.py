#!/usr/bin/env python3
"""Offline checks for the unified LLM client."""

from __future__ import annotations

import asyncio
from pathlib import Path

from shared_utils.llm import LLMClient, LLMResponse, load_llm_config
from shared_utils.llm.client import _calculate_api_cost
from shared_utils.llm.config import parse_llm_config


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    config_path = ROOT / "llm_configs" / "mock_llm.json"
    config = load_llm_config(config_path)
    assert config.provider == "mock"
    assert config.model == "mock-llm"

    client = LLMClient(config)
    response = client.generate([{"role": "user", "content": "hello"}])
    assert response.text == "mock llm response"
    assert response.prompt_tokens is not None
    assert response.completion_tokens is not None
    assert response.total_tokens == response.prompt_tokens + response.completion_tokens

    async_response = asyncio.run(client.agenerate("hello async"))
    assert async_response.text == "mock llm response"

    priced_config = parse_llm_config(
        {
            "name": "pricing-test",
            "provider": "openai_compatible",
            "client": {"base_url": "https://api.openai.com/v1"},
            "model": {"name": "gpt-4o"},
            "pricing": {
                "source": "test",
                "effective_date": "2026-07-22",
                "models": {
                    "gpt-4o-2024-11-20": {
                        "input_usd_per_1m_tokens": 2.5,
                        "cached_input_usd_per_1m_tokens": 1.25,
                        "output_usd_per_1m_tokens": 10.0,
                    }
                },
            },
        }
    )
    priced_response = LLMResponse(
        text="ok",
        model="gpt-4o-2024-11-20",
        provider="openai_compatible",
        prompt_tokens=1000,
        completion_tokens=100,
        total_tokens=1100,
        usage_details={"prompt_tokens_details": {"cached_tokens": 200}},
    )
    cost = _calculate_api_cost(priced_config, priced_response)
    assert cost["api_input_cost_usd"] == 0.002
    assert cost["api_cached_input_cost_usd"] == 0.00025
    assert cost["api_output_cost_usd"] == 0.001
    assert cost["api_cost_usd"] == 0.00325
    assert cost["pricing_status"] == "estimated_from_config"

    unmatched_response = LLMResponse(
        text="ok",
        model="unconfigured-model",
        provider="openai_compatible",
        prompt_tokens=100,
        completion_tokens=10,
    )
    unmatched = _calculate_api_cost(priced_config, unmatched_response)
    assert unmatched["api_cost_usd"] is None
    assert unmatched["pricing_status"] == "unmatched_response_model"

    official_config = load_llm_config(ROOT / "llm_configs" / "official_openai.json")
    gpt4_cost = _calculate_api_cost(
        official_config,
        LLMResponse(
            text="ok",
            model="gpt-4-0613",
            provider="openai_compatible",
            prompt_tokens=1000,
            completion_tokens=100,
            total_tokens=1100,
        ),
    )
    assert gpt4_cost["api_input_cost_usd"] == 0.03
    assert gpt4_cost["api_output_cost_usd"] == 0.006
    assert gpt4_cost["api_cost_usd"] == 0.036

    print("unified llm client offline checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
