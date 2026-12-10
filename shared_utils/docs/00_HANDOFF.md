# Handoff: TRACER Experiments Reproduction

文档更新时间：2026-07-22

## 当前环境

权威工作区：

```text
/data/users/zjj/tracer/experiments
```

服务器于 2026-07-14 重装，当前 hostname 为 `ubuntu-Rack-Server`。本地 `/home/zephyr/Project/Research/TRACER/experiments` 只是同步副本；任何环境判断和运行都应先 SSH 到远端。

```bash
ssh -F /home/zephyr/.ssh/config lab-server
```

## 目标和边界

目标是在统一控制层下复现 AGP、AgentPrune、DALA、DyLAN、GDesigner、MOC，同时保留各仓库算法和依赖边界：

- `shared_utils.llm` 统一 provider 和模型调用。
- `shared_utils/eval` 统一数据、调度、评分和日志。
- 控制层将仓库视为黑箱，通过 JSON + subprocess 交互。
- 每个仓库继续使用自己的 `.conda_env`。
- provider 必须显式配置；代码不得默认调用真实服务。

## 当前已完成

- 六仓库均已接入 `shared_utils.llm.LLMClient`。
- 六仓库均有 subprocess adapter、repo entrypoint 和 resource profile。
- `run_single_case.py` 和 `run_full_eval.py` 支持 `--mode auto|DirectAnswer|FullConnected`。
- 顶层 `run_full_experiment.py` 支持 `--samples-per-dataset N`（别名 `--limit N`），按每个 repo/dataset 固定样例上限运行；它与 `--percent` 互斥。
- `auto` 在单智能体时选择 `DirectAnswer`，在多智能体时选择 `FullConnected`；`DirectAnswer + agent_nums>1` 会明确报错。
- 六个 adapter 的 case 文件统一放在持久目录 `outputs/tmp`，可用 `SHARED_EVAL_TMPDIR` 覆盖。
- `run_full_eval.py` 默认在正式套件前对每个 repo/dataset 运行一个 preflight case。
- preflight 失败时不启动正式批次；正式运行中没有熔断，单 case 失败会记录并继续，除非显式 `--fail-fast`。
- 日志系统统一输出 `SCOREBOARD.csv`、`case_metrics.jsonl`、`error_cases.jsonl`、`run_meta.json` 和 `debug_logs/`。
- `run_full_eval.py` 支持 `--resume <suite_dir>`；已保存的 success/wrong/unscored/error case 默认跳过，`--retry-errors` 可重试普通 error。
- `run_meta.json`、`checkpoint.json` 和 `SCOREBOARD.csv` 使用同目录原子替换；JSONL 每条写入后 flush + fsync，并容忍进程中止产生的最后一条残缺行。
- OpenAI 余额/配额耗尽与普通 rate limit 分开处理：`insufficient_quota` 等错误使 suite 进入 `paused_quota`、返回退出码 75，当前 case 保持未完成并在恢复时重试。
- 官方 OpenAI 配置当前明确使用 `gpt-4`；按实际响应模型和 API usage 计算输入/输出成本，记录缓存、推理 token、请求 ID、HTTP 尝试次数和分项费用。密钥从实验根目录 `.env` 的 `OPENAI_API_KEY` 加载。
- OpenAI-compatible 网络层对断连、连接重置、超时、`URLError` 和 HTTP 429/5xx 执行指数退避重试；配置的 `max_concurrency` 已实际生效，避免多智能体并发压垮代理。

## 2026-07-11 中断运行诊断

旧运行：

```text
outputs/eval_runs/20260711-083525_eval_all_all_local-vllm-qwen32b-8003_a4_r3
```

它使用 `--sample-percent 10.0`，因此不是完整全量。计划 14,238 个 case，已尝试 11,536 个，剩余 2,702 个未执行；`run_meta.json` 保持 `status=running` 且无完成时间，最后记录到 GDesigner/HotpotQA index 428 附近，符合服务器重启造成的硬中断。

已尝试 case 的错误分类：

| 类别 | 数量 | 根因 |
| --- | ---: | --- |
| 持久临时目录缺失 | 5,188 | adapter 使用系统 `/tmp`，重启后目录不存在 |
| 多智能体 graph mask | 4,946 | 4 智能体仍使用 `DirectAnswer` 的单节点 mask |
| DALA 连接失败 | 1,402 | vLLM 服务随重启消失，8003 connection refused |

这些根因均已处理；不要续跑该旧目录，应创建新 run id。

## 多智能体验证结果

统一参数：GSM8K index 0、4 agents、1 round、`mode=auto -> FullConnected`。

Mock 套件：

```text
outputs/codex_tests/smoke_runs/20260714_preflight_multiagent_mock
```

- preflight：6/6 passed
- 正式 case：6/6 completed
- mock 输出不可评分是预期行为

vLLM 套件：

```text
outputs/codex_tests/smoke_runs/20260714_preflight_multiagent_vllm
```

- preflight：6/6 passed，六仓库都预测 `18` 且 `correct=true`
- 正式 case：6/6 completed，0 failed
- 六仓库准确率均为 1.0
- suite 状态：`completed`

## Embedding 和资源策略

重装后服务器无法稳定访问 Hugging Face，因此已把完整 SentenceTransformer 模型部署到：

```text
/data/users/zjj/tracer/models/all-MiniLM-L6-v2
```

AGP、GDesigner、MOC profile 分别注入对应的 `*_SENTENCE_TRANSFORMER_MODEL` 环境变量。实际验证过模型可以在 GDesigner 环境加载并输出 384 维 embedding。

这三个仓库的 LLM 推理通过 HTTP 请求 vLLM，本地只需要小型 embedding。`--gpu-policy auto` 对它们固定使用 CPU，避免与 vLLM 争抢显存，并规避 PyTorch/CUDA 子进程写出结果后无法退出的问题。用户显式选择其他 policy 时仍尊重用户设置。

## 当前 vLLM

```text
base_url: http://127.0.0.1:8003/v1
served model: Qwen/Qwen2.5-32B-Instruct
model snapshot: /data/hf_models/hub_cache/models--Qwen--Qwen2.5-32B-Instruct/snapshots/5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd
environment: /data/conda/envs/agentlab
GPU: 6,7
tensor parallel: 2
max model len: 2048
log: outputs/vllm/qwen2.5-32b-8003.log
pid file: outputs/vllm/qwen2.5-32b-8003.pid
```

环境启动时必须把 `/data/conda/envs/agentlab/lib` 放入 `LD_LIBRARY_PATH`，否则系统 `libstdc++` 缺少 `CXXABI_1.3.15`。当前服务为 `nohup` 进程，不会跨服务器重启自动恢复。

## 推荐 smoke 命令

```bash
cd /data/users/zjj/tracer/experiments
PYTHONPATH=. python3 shared_utils/eval/scripts/run_full_eval.py \
  --repos agentprune agp dala dylan gdesigner moc \
  --datasets gsm8k \
  --llm-config shared_utils/llm_configs/local_vllm_qwen32b_8003.json \
  --agent-nums 4 \
  --num-rounds 1 \
  --mode auto \
  --max-time 300 \
  --gpu-policy auto \
  --limit 1 \
  --run-type smoke \
  --progress plain
```

默认会先做 preflight。仅在明确需要时使用 `--skip-preflight`。

暂停或进程中断后，从原 suite 恢复：

```bash
cd /data/users/zjj/tracer/experiments
PYTHONPATH=. python3 run_full_experiment.py \
  --resume /data/users/zjj/tracer/experiments/outputs/eval_runs/<suite_id>
```

恢复时会校验 repo、dataset、LLM config、agents、rounds、mode 和样例选择参数。余额不足的当前 case 不写成终态 error；充值后会从该 case 重试。普通 error 默认保留，只有显式加 `--retry-errors` 才重试。

## 当前下一步

1. 用 mock 对六仓库 × 六数据集做小批量兼容性矩阵，优先修复 repo/dataset 特定入口和评分问题。
2. 再用 vLLM 做每组合 1 条的真实 preflight，不直接重启 10% 或全量。
3. 对真实长批次做一次暂停/恢复演练，并根据 token/cost 日志增加可选的本地预算上限。
4. 固化 vLLM 启动脚本或 systemd 用户服务，消除重启后的人工恢复步骤。

## 不变量

- 不合并 conda 环境。
- 不让控制层 import 仓库代码。
- 不在 adapter 重写算法。
- 不把 API key 写入仓库。
- 不默认选择真实 provider。
