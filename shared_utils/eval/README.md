# 统一评估层

文档更新时间：2026-07-09

方向性说明和后续计划统一维护在：

```text
shared_utils/docs/
```

尤其请阅读：

- `shared_utils/docs/00_HANDOFF.md`
- `shared_utils/docs/02_ARCHITECTURE.md`
- `shared_utils/docs/04_AGP_STATUS.md`
- `shared_utils/docs/06_NEXT_STEPS.md`

## 当前定位

`shared_utils/eval` 是统一评估控制层。它负责：

- 读取统一数据集。
- 调用仓库 adapter。
- 通过仓库自己的 `.conda_env/bin/python` 执行 repo entrypoint。
- 收集 raw answer。
- 写出评分优先的轻量实验文件。

控制层不直接 import 仓库代码。

仓库子进程资源由 `shared_utils/eval/resources` 管理。每个仓库可以有自己的 profile，用于声明本地 embedding、优化器或其它辅助模型需要多少显存。

## 当前目录

```text
shared_utils/eval/
  adapters/          # 黑箱调用壳，负责 subprocess 调用
  datasets/          # 统一 EvalRecord 数据读取
  repo_entrypoints/  # 在各仓库 .conda_env 中运行
  resources/         # repo 级资源 profile 和 GPU/CPU 策略
  run_logging.py     # SCOREBOARD/case_metrics/debug_logs 写盘
  scripts/           # CLI
```

## 输出约定

单样例 smoke 或 eval 需要留档时，在原命令后增加：

```bash
--save-run --run-type smoke
```

默认输出到：

```text
outputs/smoke_runs/<run_id>/
```

正式评估使用：

```bash
--save-run --run-type eval
```

默认输出到：

```text
outputs/eval_runs/<run_id>/
```

每个 run 目录保持轻量：

```text
SCOREBOARD.csv       # 核心汇总指标
case_metrics.jsonl   # case 级核心指标
run_meta.json        # 命令、时间、hostname 等元信息
debug_logs/          # stdout/stderr/raw result/error/LLM call trace
```

`SCOREBOARD.csv` 和 `case_metrics.jsonl` 优先突出：

```text
Task Score, Input Tokens, Output Tokens, Comm. Tokens, API Cost,
LLM Calls, p50 Latency, p95 Latency
```

stdout/stderr、raw result 和每次 LLM call trace 只放在 `debug_logs/`，不混入主评分表。

## 批量评估

跨仓库、跨数据集单轮评估入口：

```bash
cd /data/users/zjj/tracer/experiments
PYTHONPATH=. python3 shared_utils/eval/scripts/run_full_eval.py \
  --llm-config shared_utils/llm_configs/mock_llm.json \
  --agent-nums 1 \
  --num-rounds 1 \
  --limit 1 \
  --gpu-policy cpu \
  --max-time 30 \
  --run-type smoke
```

默认会调度全部已注册仓库：

```text
agp, agentprune, dala, dylan, gdesigner, moc
```

以及全部 canonical 数据集：

```text
mmlu, mmlu_pro, gsm8k, math500, hotpotqa, humaneval_plus
```

正式 vLLM 小批量可把 `--llm-config` 换成 vLLM 配置，并去掉或调大 `--limit`。

需要运行固定规模时，也可以使用顶层入口。下面的命令会对每个仓库在每个数据集上最多运行
100 个样例，即六仓库 × 六数据集最多 3600 个 case；不足 100 条的数据集会使用其全部样例：

```bash
cd /data/users/zjj/tracer/experiments
python3 ./run_full_experiment.py \
  --agent-nums 4 \
  --num-rounds 3 \
  --samples-per-dataset 100 \
  --llm-config shared_utils/llm_configs/local_vllm_qwen32b_8003.json \
  --max-time 120 \
  --gpu-policy auto
```

`--samples-per-dataset`（别名 `--limit`）与百分比参数 `--percent` 互斥，避免两种抽样规则叠加。

批量 run 会生成一个 suite 目录：

```text
outputs/eval_runs/<suite_id>/
  SCOREBOARD.csv       # 每个 repo/dataset 一行的总表
  case_metrics.jsonl   # 所有 case 的核心指标
  error_cases.jsonl    # 失败 case 的摘要和 record
  plan.json            # 本次调度计划
  run_meta.json        # suite 元信息
  <repo>/<dataset>/
    SCOREBOARD.csv
    case_metrics.jsonl
    case_results.jsonl
    error_cases.jsonl
    debug_logs/
```

`run_full_eval.py` 默认失败继续；单个 case 超过 `--max-time` 会由 adapter 杀掉子进程并记录为
`TimeoutError`。如需首错停止，增加 `--fail-fast`。进度显示默认 `--progress auto`，无 `tqdm`
时使用内置 plain 进度条。

## 当前已验证

AGP 单轮 mock：

```bash
cd /data/users/zjj/tracer/experiments
PYTHONPATH=. python3 shared_utils/eval/scripts/run_single_case.py \
  --repo agp \
  --dataset gsm8k \
  --index 0 \
  --llm-config shared_utils/llm_configs/mock_llm.json \
  --agent-nums 1 \
  --num-rounds 1 \
  --max-time 30
```

已跑通，raw answer 为 `["mock llm response"]`。

AGP vLLM 单轮也已跑通，`prediction` 为 `"18"`，`correct` 为 `true`。

AgentPrune 单轮 mock 也已跑通：

```bash
cd /data/users/zjj/tracer/experiments
PYTHONPATH=. python ./shared_utils/eval/scripts/run_single_case.py \
  --repo agentprune \
  --dataset gsm8k \
  --index 0 \
  --llm-config ./shared_utils/llm_configs/mock_llm.json \
  --agent-nums 1 \
  --num-rounds 1 \
  --max-time 30 \
  --gpu-policy auto
```

mock 输出不可评分，因此 `prediction` 和 `correct` 为 `null` 是预期。

默认资源策略：

```bash
--gpu-policy auto
```

如果用户没有设置 `CUDA_VISIBLE_DEVICES`，adapter 会根据 `shared_utils/eval/resources/profiles/agp.json` 自动选择满足显存需求的 GPU。

AGP profile 还会在服务器本地模型路径存在时注入：

```text
AGP_SENTENCE_TRANSFORMER_MODEL=/home/ubuntu/rina/all-MiniLM-L6-v2
```

这样真实 vLLM 测试不会因为 profile embedding 重新访问 HuggingFace 而失败。
