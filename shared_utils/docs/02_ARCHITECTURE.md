# Architecture

文档更新时间：2026-07-22

## 总体分层

```text
shared_utils/llm
  显式 provider 配置和统一 LLMClient
  mock / vLLM / 私有池 / 官方 API / Ollama

各仓库底层 LLM wrapper
  保留仓库原来的 gen / agen 等接口
  转调 shared_utils.llm.LLMClient

shared_utils/eval/datasets
  只读取统一 shared 数据目录
  输出 EvalRecord

shared_utils/eval/adapters
  控制层的薄黑箱调用壳
  写 request JSON、配置子进程环境、读取 result JSON

shared_utils/eval/repo_entrypoints
  在仓库自己的 .conda_env 中运行
  import 并调用仓库算法

shared_utils/eval/scripts
  run_single_case.py
  run_full_eval.py（默认 preflight）

shared_utils/eval/resources
  repo profile、环境变量和 GPU/CPU 策略

shared_utils/eval/run_logging.py
  SCOREBOARD / case metrics / errors / checkpoints / debug traces
```

## 环境边界

每个仓库必须保留自己的 `./.conda_env`。统一的是 JSON 协议，不是 Python 环境：

```text
EvalRecord -> request.json -> repo .conda_env subprocess
           <- result.json  <- raw answer + metadata
```

这样可以隔离 torch、torch-geometric、transformers、Autogen 和 OpenAI SDK 等版本冲突。控制层不得直接 import 仓库代码。

## Adapter 边界

Adapter 只负责：

1. 接收 `EvalRecord`。
2. 解析共享 graph mode。
3. 在持久临时根目录写 request JSON。
4. 通过仓库 `.conda_env/bin/python` 启动 repo entrypoint。
5. 读取 result JSON，抽取 prediction 并写 debug artifacts。

Adapter 不负责重写仓库图、Agent、Prompt、Runner 或决策算法，也不直接请求 LLM API。

case 临时目录默认位于：

```text
/data/users/zjj/tracer/experiments/outputs/tmp
```

可以用 `SHARED_EVAL_TMPDIR` 覆盖。不要使用系统 `/tmp` 作为默认根目录，因为服务器重启或系统清理会破坏运行中的路径假设。

## Repo entrypoint 边界

Repo entrypoint 运行在仓库环境内，负责：

- 解析 request JSON。
- 设置仓库级 LLM 配置环境变量。
- 构造仓库 Graph/Runner/Agent。
- 执行单个 case。
- 写出 raw answer、仓库 metadata 和捕获日志。

它不负责跨仓库调度、全局评分、密钥管理或批次恢复。

## 多智能体 mode 语义

共享 CLI 支持：

- `auto`：1 agent -> `DirectAnswer`；多于 1 agent -> `FullConnected`。
- `DirectAnswer`：严格的单智能体 baseline，`agent_nums>1` 会报错。
- `FullConnected`：按 `agent_nums` 构造 N×N spatial/temporal mask。

2026-07-11 的失败运行把 4 agents 和 `DirectAnswer` 组合，导致 AGP、AgentPrune、GDesigner 的 mask 仍为 1×1。现在 mode 会在进入 adapter 前和 adapter 内双重解析，避免静默构造错误拓扑。

DALA 和 DyLAN 内部不复用相同的 graph mask 类型，但统一 metadata 仍记录解析后的共享 mode；它们继续使用各自原生多 Agent 激活逻辑。

## LLM 配置原则

仓库内部不得写死真实 provider。调用方必须显式传递 JSON 配置，例如：

```text
shared_utils/llm_configs/mock_llm.json
shared_utils/llm_configs/local_vllm_qwen32b_8003.json
```

未配置时应报错，不能隐式落到 vLLM、OpenAI 或私有池。真实 key 只允许通过环境变量解析，不写入配置文件。

## 资源和 embedding

Repo profile 位于：

```text
shared_utils/eval/resources/profiles/{repo}.json
```

通用 policy：

- `auto`：按 adapter/profile 默认策略选择。
- `force-auto`：忽略调用者已有的 `CUDA_VISIBLE_DEVICES`，重新规划。
- `cpu`：对子进程设置 `CUDA_VISIBLE_DEVICES=""`。
- `none`：不修改资源环境变量。

AGP、GDesigner、MOC 需要本地 `all-MiniLM-L6-v2`：

```text
/data/users/zjj/tracer/models/all-MiniLM-L6-v2
```

三者的 LLM 推理走 HTTP，本地 embedding 很小。因此 adapter 在 `gpu-policy=auto` 下使用 CPU；这样 vLLM 独占 GPU 6/7，也避免已观察到的 PyTorch/CUDA 线程组退出僵死。显式 `force-auto` 等 policy 仍可用于诊断。

## Preflight 与失败策略

`run_full_eval.py` 默认对每个实际计划的 repo/dataset 组合先执行一个 case：

```text
plan -> per-combination preflight -> suite run
```

输出位于 suite 目录：

```text
preflight/preflight_results.jsonl
preflight/summary.json
preflight/debug_logs/
```

任一 preflight 失败时，suite 标记 `preflight_failed` 并且不启动正式批次。可显式使用 `--skip-preflight` 跳过。

这不是运行时熔断：正式批次开始后，case 失败会写入 `error_cases.jsonl` 并继续；只有用户显式传入 `--fail-fast` 才会首错停止。

## 日志和结果

每个运行目录包含：

```text
run_meta.json
SCOREBOARD.csv
case_metrics.jsonl
error_cases.jsonl
checkpoint.json
pause_events.jsonl
cases/
debug_logs/
```

`LLMClient` 通过 `SHARED_LLM_TRACE_JSONL` 记录 calls、tokens、latency、cost 和错误。批次是否完成必须以 `run_meta.status`、完成时间和 case 计数共同判断，不能仅看目录存在。

## Checkpoint、暂停和恢复

组合目录的 `case_metrics.jsonl` 是 case 完成状态的权威日志；suite 级文件可由各组合日志重建。每个成功 case 先原子写入 `cases/<index>.json`，再追加终态 metric，避免恢复时跳过尚未完整保存结果的 case。

`run_meta.json`、`checkpoint.json` 和 scoreboard 使用临时文件 + `os.replace()` 原子更新。JSONL 每条追加后执行 `fsync`；resume 开始时只截去最后一条被硬中断破坏的尾部残片并写入 `recovery_events.jsonl`，中间损坏仍明确报错。

恢复入口为 `--resume <suite_dir>`：

- success、wrong、unscored 默认跳过。
- 普通 error 默认保留；`--retry-errors` 才重试。
- `insufficient_quota`、余额耗尽等错误不写入当前 case 的终态 metric，而是写 `pause_events.jsonl`，将组合和 suite 标记为 `paused_quota` 并返回 75。
- 充值后恢复会重试触发暂停的当前 case，并继续后续计划。
- 普通 `rate_limit_exceeded` 仍由 LLM client 的 retry/backoff 处理，不误判为余额耗尽。
- resume 会校验 repo、dataset、LLM config、agents、rounds、mode 和选择范围；计划不一致时拒绝混写原目录。

## 当前调用链示例

```text
run_full_eval.py
  -> resolve_graph_mode(auto, 4) == FullConnected
  -> preflight AGP/GSM8K[0]
  -> AGPAdapter
  -> build_repo_env(policy=cpu, local embedding path)
  -> AGP/.conda_env/bin/python agp_run_one.py
  -> AGP Graph / Agents / PromptSet
  -> shared_utils.llm.LLMClient
  -> http://127.0.0.1:8003/v1
  -> result.json
  -> case_metrics + scoreboard + debug logs
```
