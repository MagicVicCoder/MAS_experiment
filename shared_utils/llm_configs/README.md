# 通用 LLM 配置

文档更新时间：2026-07-09

整体方向请看：

- `shared_utils/docs/00_HANDOFF.md`
- `shared_utils/docs/02_ARCHITECTURE.md`

本目录只存放 provider/model 配置。

## 当前配置

- `mock_llm.json`：离线 mock。
- `local_vllm_qwen32b_8003.json`：服务器 `8003` vLLM Qwen2.5-32B。
- `official_openai.json`：官方 OpenAI GPT-4 配置。
- `official_openai_gpt4o.json`：官方 OpenAI GPT-4o 配置。
- `official_openai_gpt41.json`：官方 OpenAI GPT-4.1 配置。
- `private_pool_openai_compatible.json`：私有 OpenAI-compatible API 模板。
- `local_ollama.json`：本地 Ollama 模板。

## 字段约定

- `provider`：`openai_compatible`、`ollama` 或 `mock`。
- `client`：`base_url`、鉴权、超时、重试和额外 header/body。
- `model`：模型名和服务端元信息。
- `generation_defaults`：默认生成参数。
- `experiment_defaults`：评估调度默认参数。
- `smoke_test`：连通性测试参数。

## 当前 vLLM 服务

`local_vllm_qwen32b_8003.json`：

- API：`http://127.0.0.1:8003/v1`
- 模型：`Qwen/Qwen2.5-32B-Instruct`
- 接口：OpenAI-compatible `/v1/models`、`/v1/chat/completions`
- 当前服务上下文：`2048`

## Smoke Test

```bash
cd /data/users/zjj/tracer/experiments
python3 shared_utils/test/api_smoke_test.py shared_utils/llm_configs/local_vllm_qwen32b_8003.json --dry-run
```

实际测试由使用者手动运行：

```bash
python3 shared_utils/test/api_smoke_test.py shared_utils/llm_configs/local_vllm_qwen32b_8003.json
```
