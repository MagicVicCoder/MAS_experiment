# AGP Status

文档更新时间：2026-07-14

## 当前完成状态

AGP 已完成：

- LLM wrapper 接入 `shared_utils.llm.LLMClient`，必须显式指定配置。
- 去除旧 OpenAI SDK、`class-registry`、`shortuuid` 等当前链路依赖。
- 通过 subprocess 在 AGP 自己的 `.conda_env` 中运行。
- 支持统一单 case、full eval、日志、resource profile 和 preflight。
- mock embedding 与真实 SentenceTransformer embedding 均可用。
- 单智能体 mock/vLLM 历史基线通过。
- 4 agents × 1 round 的 mock 和 vLLM 基线通过。

## 多智能体修复

旧代码将 `DirectAnswer` mask 固定为 1×1，但 2026-07-11 的批次传入了 4 agents，导致 graph mask 维度错误。

当前规则：

- `mode=auto, agent_nums=1` -> `DirectAnswer`
- `mode=auto, agent_nums>1` -> `FullConnected`
- `DirectAnswer, agent_nums>1` -> 明确报错
- `FullConnected` -> 构造 N×N spatial/temporal masks

AGP 4 智能体 vLLM 已验证：

```text
prediction=18
correct=true
mode=FullConnected
LLM calls=5
```

## Embedding 策略

本地模型：

```text
/data/users/zjj/tracer/models/all-MiniLM-L6-v2
```

通过 profile 注入：

```text
AGP_SENTENCE_TRANSFORMER_MODEL=/data/users/zjj/tracer/models/all-MiniLM-L6-v2
```

AGP 的模型推理实际走 vLLM HTTP，本地 embedding 体量很小。`gpu-policy=auto` 现在固定使用 CPU embedding，以避免：

- 与 vLLM GPU 6/7 竞争。
- GPU embedding 子进程已经写出正确 result JSON，但 PyTorch/CUDA 线程组无法退出。

显式传入非 auto policy 时仍按用户选择执行。

## 统一评估层文件

- `shared_utils/eval/adapters/agp.py`
- `shared_utils/eval/repo_entrypoints/agp_run_one.py`
- `shared_utils/eval/resources/profiles/agp.json`
- `shared_utils/eval/scripts/run_single_case.py`
- `shared_utils/eval/scripts/run_full_eval.py`

## 推荐验证命令

```bash
cd /data/users/zjj/tracer/experiments
PYTHONPATH=. python3 shared_utils/eval/scripts/run_single_case.py \
  --repo agp \
  --dataset gsm8k \
  --index 0 \
  --llm-config shared_utils/llm_configs/local_vllm_qwen32b_8003.json \
  --agent-nums 4 \
  --num-rounds 1 \
  --mode auto \
  --max-time 300 \
  --gpu-policy auto \
  --save-run \
  --run-type smoke
```

## 当前注意事项

- mock 输出不可评分属于预期；工程验证看 subprocess、拓扑、日志和结果文件是否完成。
- AGP 原生 eval 脚本仍包含 `model.pth` 等硬编码；统一控制层没有依赖这些脚本。
- 当前只验证了 GSM8K 多智能体基线，其他 dataset 必须先走 preflight。
- 不要恢复旧 `/home/ubuntu/rina/all-MiniLM-L6-v2` 路径；服务器重装后的权威路径在 `/data/users/zjj/tracer/models/`。
