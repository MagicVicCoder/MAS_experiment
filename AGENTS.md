# TRACER Experiments Agent Guide

更新时间：2026-07-22

这是 Codex/后继 AI 进入本工作区时应优先阅读的入口。完整交接文档在 `shared_utils/docs/`，推荐阅读顺序：

1. `shared_utils/docs/README.md`
2. `shared_utils/docs/00_HANDOFF.md`
3. `shared_utils/docs/01_TIMELINE.md`
4. `shared_utils/docs/02_ARCHITECTURE.md`
5. `shared_utils/docs/03_REPO_STATUS.md`
6. `shared_utils/docs/06_NEXT_STEPS.md`

## 当前目标

在服务器 `/data/users/zjj/tracer/experiments` 下统一复现六个多智能体/LLM 仓库实验：AGP、AgentPrune、DALA、DyLAN、GDesigner、MOC。

- 统一 LLM 调用配置和接口。
- 统一数据集读取、运行调度、输出和评分。
- 保持每个仓库作为黑箱：输入题目，输出答案。
- 每个仓库继续使用自己的 `./.conda_env`，不要合并环境。

## 远端工作区和 SSH

权威工作区在服务器，本地目录只作为同步副本或操作缓存：

```text
remote: /data/users/zjj/tracer/experiments
local:  /home/zephyr/Project/Research/TRACER/experiments
```

SSH：

```bash
ssh -F /home/zephyr/.ssh/config lab-server
```

服务器于 2026-07-14 重装，当前 hostname 为：

```text
ubuntu-Rack-Server
```

开始修改、测试或判断环境状态前，必须先确认远端：

```bash
ssh -F /home/zephyr/.ssh/config lab-server hostname
ssh -F /home/zephyr/.ssh/config lab-server 'cd /data/users/zjj/tracer/experiments && pwd'
```

各仓库测试必须使用其远端 `.conda_env`，例如：

```text
/data/users/zjj/tracer/experiments/MOC/.conda_env/bin/python
```

## 工程共识

- 控制层在 `shared_utils/eval`，不得直接 import 仓库代码。
- adapter 只构造 request JSON、启动仓库子进程、读取 result JSON。
- 仓库内部只在最底层 LLM wrapper 接 `shared_utils.llm.LLMClient`。
- LLM provider 必须显式配置，不得默认调用 vLLM、官方 API 或私有池。
- `agent_nums=1` 才可使用 `DirectAnswer`；多智能体必须使用 `FullConnected`。CLI 默认 `--mode auto` 自动处理。
- adapter 临时文件使用远端持久目录 `outputs/tmp`，不得依赖系统 `/tmp`。
- 正式批次默认先执行每个 repo/dataset 一个样例的 preflight；不使用运行中熔断。
- full eval 每个 case 后持久化检查点；用 `run_full_experiment.py --resume <suite_dir>` 从原运行恢复。
- OpenAI `insufficient_quota`/余额耗尽时必须安全暂停为 `paused_quota`（退出码 75），不得把后续 case 批量记为失败。
- 先 mock，再 vLLM，再小批量，最后才运行全量。

## 当前状态

- 六仓库均已接入统一 LLM、subprocess adapter、repo entrypoint 和资源 profile。
- 六仓库均通过 GSM8K index 0、4 智能体、1 轮 mock 测试。
- 六仓库均通过同配置的 Qwen2.5-32B vLLM 测试，预测均为 `18`，`correct=true`。
- mock 和 vLLM 的全套 preflight 均为 6/6；对应正式单样例套件也均为 6/6。
- AGP/GDesigner/MOC 的本地 embedding 已固定到：

```text
/data/users/zjj/tracer/models/all-MiniLM-L6-v2
```

- 它们在 `--gpu-policy auto` 下使用 CPU embedding；LLM 仍通过 HTTP 请求 vLLM，避免 GPU 竞争和 PyTorch/CUDA 退出僵死。
- 已支持逐 case 原子保存、suite 恢复、普通 error 可选重试和 OpenAI 余额耗尽暂停。

## 当前 vLLM

```text
base_url: http://127.0.0.1:8003/v1
model: Qwen/Qwen2.5-32B-Instruct
config: shared_utils/llm_configs/local_vllm_qwen32b_8003.json
GPU: 6,7 (tensor parallel 2)
log: outputs/vllm/qwen2.5-32b-8003.log
pid: outputs/vllm/qwen2.5-32b-8003.pid
```

该服务是 `nohup` 部署，不是 systemd 服务；服务器重启后需要重新启动并检查 `/health`。

## 推荐验证命令

六仓库、4 智能体、1 轮 mock，并执行默认 preflight：

```bash
cd /data/users/zjj/tracer/experiments
PYTHONPATH=. python3 shared_utils/eval/scripts/run_full_eval.py \
  --repos agentprune agp dala dylan gdesigner moc \
  --datasets gsm8k \
  --llm-config shared_utils/llm_configs/mock_llm.json \
  --agent-nums 4 \
  --num-rounds 1 \
  --mode auto \
  --max-time 60 \
  --gpu-policy auto \
  --limit 1 \
  --run-type smoke
```

真实模型只需将配置替换为 `local_vllm_qwen32b_8003.json`，并把 `--max-time` 调到 300。

## 不要做

- 不要合并六个仓库的 conda 环境。
- 不要让控制层直接 import 仓库代码。
- 不要把真实 API key 写进配置文件。
- 不要在 adapter 中重写仓库算法。
- 不要默认调用任何真实 provider。
- 不要跳过远端检查后仅根据本地副本判断状态。
