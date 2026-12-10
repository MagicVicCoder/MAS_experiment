# Next Steps

文档更新时间：2026-07-22

## 当前稳定基线

截至 2026-07-14：

- 六仓库都已接入统一 LLM 和 subprocess 评估层。
- 六仓库的 GSM8K index 0、4 agents、1 round mock 测试通过。
- 六仓库的同配置 Qwen2.5-32B vLLM 测试通过，均预测 `18`。
- mock 与 vLLM suite 的默认 preflight 都是 6/6。
- 多智能体自动使用 `FullConnected`。
- 临时文件使用 `outputs/tmp`。
- AGP/GDesigner/MOC 使用稳定本地 CPU embedding。
- full eval 已支持逐 case 原子检查点、`--resume` 和 OpenAI 余额耗尽安全暂停。

基线结果：

```text
outputs/codex_tests/smoke_runs/20260714_preflight_multiagent_mock
outputs/codex_tests/smoke_runs/20260714_preflight_multiagent_vllm
```

不要把 2026-07-11 的中断运行继续当成待续跑任务；它的所有已尝试 case 都因工程配置失败。

## 第一优先级：六仓库 × 六数据集兼容矩阵

先用 mock、每组合 1 条验证完整矩阵：

```bash
cd /data/users/zjj/tracer/experiments
PYTHONPATH=. python3 shared_utils/eval/scripts/run_full_eval.py \
  --repos agentprune agp dala dylan gdesigner moc \
  --datasets mmlu mmlu_pro gsm8k math500 hotpotqa humaneval_plus \
  --llm-config shared_utils/llm_configs/mock_llm.json \
  --agent-nums 4 \
  --num-rounds 1 \
  --mode auto \
  --max-time 120 \
  --gpu-policy auto \
  --limit 1 \
  --run-type smoke \
  --progress plain
```

重点检查：

- repo entrypoint 是否真正支持该 dataset/qtype。
- MMLU/MMLU-Pro 的选项格式和答案抽取。
- HotpotQA 长 context 是否超过 vLLM 的 2048 context limit。
- HumanEval+ 是否只生成代码，以及执行评分是否完整。
- MATH-500 的答案规范化是否误丢 LaTeX、分数或 boxed answer。

mock 只验证工程链路，不验证答案正确率。修复完整矩阵后，再用 vLLM 对每组合 1 条执行同样 preflight。

## 已完成：断点续跑与余额暂停

2026-07-22 已完成：

- `run_full_eval.py --resume <suite_dir>` 和 `run_full_experiment.py --resume <suite_dir>`。
- success/wrong/unscored/error 的持久状态恢复；普通 error 可用 `--retry-errors` 重试。
- 原子 `run_meta.json`、`checkpoint.json`、scoreboard 与 fsync JSONL。
- 最后一条截断 JSONL 尾部修复、recovery event 和 suite metrics 重建。
- resume 参数与 plan index 校验。
- OpenAI `insufficient_quota` 安全暂停，退出码 75；当前 case 在充值后重试。

开始大批次前仍应先做一次人为中断和一次合成 quota 暂停演练，确认外层调度器会保留退出码 75，而不是把它当成永久失败删除运行目录。

## 第二优先级：小批量、容量与预算估算

兼容矩阵通过后：

1. mock：每组合 `--limit 5`。
2. vLLM：每组合 `--limit 1`。
3. vLLM：按数据集分别 `--limit 5`，记录 tokens、latency、context length 和错误率。
4. 根据实测单 case 成本估算 10%/全量运行时长和输出空间。

不要一次混跑所有数据集后才分析错误；应按 dataset 逐步扩大，便于归因。

## 第三优先级：vLLM 可恢复部署

当前服务：

```text
http://127.0.0.1:8003/v1
Qwen/Qwen2.5-32B-Instruct
GPU 6,7
```

当前是 `nohup` 进程，服务器重启后不会恢复。建议增加受版本控制的启动/停止/健康检查脚本，或 systemd 用户服务，至少包含：

- 固定 `/data/conda/envs/agentlab`。
- 设置正确的 `LD_LIBRARY_PATH`。
- 固定 model snapshot、served model name、GPU 6/7、TP=2、port 8003 和 max model len。
- PID/log 文件管理。
- 启动前检查端口、GPU 占用和模型路径。
- 启动后轮询 `/health` 和 `/v1/models`。

## 失败分类顺序

后续遇到失败时按以下顺序判断：

1. preflight 是否已阻止正式批次。
2. vLLM `/health`、port 8003 和 model name。
3. `run_meta.json`、`error_cases.jsonl` 和对应 `debug_logs/errors/`。
4. graph mode 是否为多智能体所需的 `FullConnected`。
5. repo subprocess 是否使用持久 `outputs/tmp`。
6. embedding 环境变量是否指向 `/data/users/zjj/tracer/models/all-MiniLM-L6-v2`。
7. prompt + max_tokens 是否超过 2048 context limit。
8. answer extraction/scorer 是否适配该 dataset。

## 已完成、不要重复的任务

- 不需要再次实现六仓库 adapter 或 repo entrypoint。
- 不需要再次把 DALA、DyLAN 纳入 full eval。
- 不需要为 AGP/GDesigner/MOC 下载同一个 embedding 到仓库目录。
- 不要恢复旧 `/home/ubuntu/rina/all-MiniLM-L6-v2` 路径。
- 不要继续使用 `DirectAnswer + 4 agents`。
- 不要把旧 10% 运行的 11,536 个工程错误当成模型失败。

## 不要做

- 不要把所有仓库塞进一个 conda 环境。
- 不要让控制层直接 import 仓库代码。
- 不要在 adapter 中重写仓库算法。
- 不要在仓库代码中默认真实 provider。
- 不要把 API key 写入配置文件。
- 不要为了避免错误而添加静默运行时熔断；使用 preflight、显式错误记录和可恢复运行。
