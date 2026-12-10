# 统一 LLM 接口使用说明

文档更新时间：2026-07-09

未来方向和整体架构以 `shared_utils/docs` 为准：

- `shared_utils/docs/00_HANDOFF.md`
- `shared_utils/docs/02_ARCHITECTURE.md`
- `shared_utils/docs/06_NEXT_STEPS.md`

本文只说明 `shared_utils.llm` 的接口用法。

## 目标

`shared_utils.llm` 把不同来源的 LLM 服务封装成稳定的 `generate/agenerate` 调用。

支持：

- `openai_compatible`：官方 OpenAI、私有池、vLLM。
- `ollama`：本地 Ollama。
- `mock`：离线 mock。

这层不处理仓库自己的 prompt、answer parsing、dataset postprocess 或评估指标。

## 基本用法

必须显式传入配置文件，不要在仓库代码里写死真实 provider。

```python
from shared_utils.llm import LLMClient

client = LLMClient.from_config("shared_utils/llm_configs/mock_llm.json")
response = client.generate([
    {"role": "user", "content": "hello"}
])

print(response.text)
print(response.usage)
```

切换 provider 时只换配置：

```python
client = LLMClient.from_config("shared_utils/llm_configs/local_vllm_qwen32b_8003.json")
client = LLMClient.from_config("shared_utils/llm_configs/official_openai.json")
client = LLMClient.from_config("shared_utils/llm_configs/private_pool_openai_compatible.json")
```

## 异步调用

```python
from shared_utils.llm import LLMClient

client = LLMClient.from_config("shared_utils/llm_configs/mock_llm.json")
response = await client.agenerate([
    {"role": "user", "content": "hello"}
])
```

当前 `agenerate()` 内部用 `asyncio.to_thread()` 包同步请求，便于先接入仓库。后续大规模并发再考虑真正 async HTTP。

## 返回对象

```python
LLMResponse(
    text: str,
    model: str,
    provider: str,
    prompt_tokens: int | None,
    completion_tokens: int | None,
    total_tokens: int | None,
    finish_reason: str | None,
    raw: Mapping[str, Any],
)
```

常用字段：

```python
response.text
response.usage
response.raw
```

## 配置文件

目录：

```text
shared_utils/llm_configs/
```

当前配置：

- `mock_llm.json`
- `local_vllm_qwen32b_8003.json`
- `official_openai.json`
- `private_pool_openai_compatible.json`
- `local_ollama.json`

密钥规则：

- 推荐通过 `api_key_env` 引用环境变量。
- 不要把真实 key 写入仓库。

## 仓库接入原则

每个仓库只改最底层 LLM wrapper，保留原仓库调用形状，例如 `gen/agen`。

示例：

```python
from shared_utils.llm import LLMClient


class GPTChat:
    def __init__(self, config_path):
        self.client = LLMClient.from_config(config_path)

    async def agen(self, messages, max_tokens=None, temperature=None, num_comps=None):
        response = await self.client.agenerate(
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return response.text
```

不要在 wrapper 中默认调用 vLLM、官方 API 或私有池。配置必须由环境变量、CLI 参数或配置文件显式指定。

