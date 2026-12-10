# Timeline

文档更新时间：2026-07-22

## 文档写作顺序

当前方向性文档统一写入 `shared_utils/docs/`，写作和阅读顺序为：

1. `README.md`
2. `00_HANDOFF.md`
3. `01_TIMELINE.md`
4. `02_ARCHITECTURE.md`
5. `03_REPO_STATUS.md`
6. `04_AGP_STATUS.md`
7. `05_DATASETS.md`
8. `06_NEXT_STEPS.md`

旧文档入口已经改为指向本目录，不再维护独立的未来计划。

## 2026-07-09 阶段 1：仓库和模型状态梳理

完成内容：

- 服务器实验目录确认：`/data/users/zjj/tracer/experiments`
- 当前仓库：
  - `AgentPrune`
  - `AGP`
  - `Cost-Effective-Communication`
  - `DyLAN`
  - `GDesigner`
  - `MOC`
- 确认 `/data/hf_models` 下有 `Qwen2.5-32B-Instruct`。
- 确认 `8003` 端口是 vLLM OpenAI-compatible 服务：
  - base URL：`http://127.0.0.1:8003/v1`
  - model：`Qwen/Qwen2.5-32B-Instruct`
  - max_model_len：`2048`

## 2026-07-09 阶段 2：API smoke test

完成内容：

- 新增 `shared_utils/test/api_smoke_test.py`。
- 新增 smoke test JSON：
  - `official_openai.json`
  - `private_pool_openai_compatible.json`
  - `local_ollama.json`
  - `local_vllm_qwen32b_8003.json`
  - legacy：`local_vllm_qwen_8002.json`
- 脚本只使用 Python 标准库。
- 配置文件只预留 key 位置，不写真实密钥。

## 2026-07-09 阶段 3：通用 LLM 配置和统一 LLM client

完成内容：

- 新增 `shared_utils/llm_configs`：
  - `mock_llm.json`
  - `local_vllm_qwen32b_8003.json`
  - `official_openai.json`
  - `private_pool_openai_compatible.json`
  - `local_ollama.json`
- 新增 `shared_utils/llm`：
  - `LLMClient`
  - `LLMConfig`
  - `LLMResponse`
  - openai-compatible / ollama / mock provider
- 离线 mock 验证通过。

## 2026-07-09 阶段 4：AGP LLM 接口改造

完成内容：

- `AGP/llm/gpt_chat.py` 改为调用 `shared_utils.llm.LLMClient`。
- 不再默认 vLLM；必须显式通过 `AGP_LLM_CONFIG` 或 `--llm_name` 选择配置。
- `AGP_LLM_CONFIG` 优先级最高。
- 支持别名：
  - `mock`
  - `official_openai`
  - `private_pool`
  - `local_vllm_qwen32b_8003`
  - `ollama`
- AGP LLM wrapper 的 sync/async mock 验证通过。

## 2026-07-09 阶段 5：AGP 依赖收缩

完成内容：

- 新增 `AGP/requirements-agp-min.txt`。
- 移除旧接口依赖：
  - `openai`
  - `httpx`
  - `tenacity`
  - `tiktoken`
- 去除 `class-registry`，改成内置 dict registry。
- 去除 `shortuuid`，改成标准库 `uuid`。
- `AGP/tools/reader/readers.py` 改延迟导入，避免只用 JSONL 时强制安装文档/音频 reader 依赖。

## 2026-07-09 阶段 6：统一评估层和 AGP 单样例 mock

完成内容：

- 新增 `shared_utils/eval`。
- 确认设计：统一控制层不直接 import 仓库代码，而是通过 subprocess 调用仓库自己的 `.conda_env/bin/python`。
- 新增 AGP adapter：
  - `shared_utils/eval/adapters/agp.py`
- 新增 AGP repo entrypoint：
  - `shared_utils/eval/repo_entrypoints/agp_run_one.py`
- 新增统一单样例 CLI：
  - `shared_utils/eval/scripts/run_single_case.py`
- AGP + GSM8K + mock + 单 agent + 单 round 跑通。

## 2026-07-09 阶段 7：文档集中整理

完成内容：

- 将未来开发方向统一集中到 `shared_utils/docs/06_NEXT_STEPS.md`。
- 将交接入口统一到 `shared_utils/docs/00_HANDOFF.md`。
- 将架构共识统一到 `shared_utils/docs/02_ARCHITECTURE.md`。
- 将旧入口文档改为指向 `shared_utils/docs/`。
- 删除或修正过期描述：
  - 不再建议优先改 `Cost-Effective-Communication`。
  - 不再允许仓库默认调用 vLLM。
  - 不再建议统一 conda 环境。

## 2026-07-09 阶段 8：AGP vLLM 单样例和资源选择

完成内容：

- 用户使用 `CUDA_VISIBLE_DEVICES=3` 跑通 AGP + vLLM 8003 + GSM8K index 0。
- 输出 `prediction="18"`，`correct=true`。
- 确认此前 OOM 来自 AGP 本地 `sentence-transformers/all-MiniLM-L6-v2` profile embedding，不是 vLLM API。
- 新增 `shared_utils/eval/resources`：
  - 按 repo 维护资源 profile。
  - adapter 启动子进程前自动设置 `CUDA_VISIBLE_DEVICES`。
  - 默认尊重用户手动设置。
  - 支持 `auto`、`force-auto`、`cpu`、`none` 策略。
- 自动资源选择已验证：
  - 未手动设置 `CUDA_VISIBLE_DEVICES`。
  - resource planner 选择 GPU3。
  - 注入 `AGP_SENTENCE_TRANSFORMER_MODEL=/home/ubuntu/rina/all-MiniLM-L6-v2`。
  - AGP + vLLM 8003 + GSM8K index 0 输出 `correct=true`。

## 2026-07-09 阶段 9：AgentPrune mock 单样例

完成内容：

- AgentPrune LLM wrapper 接入 `shared_utils.llm.LLMClient`。
- AgentPrune 支持 `AGENTPRUNE_LLM_CONFIG` 显式指定 LLM 配置。
- AgentPrune 支持 `--llm_name` 使用 shared config alias 或 JSON 路径。
- 去除 AgentPrune LLM wrapper 对旧 OpenAI SDK、tenacity、dotenv 的依赖。
- AgentPrune `gen()` 从 `pass` 改成统一 LLM 同步调用。
- AgentPrune `LLMRegistry`、`AgentRegistry`、`PromptSetRegistry` 改成内置 dict registry。
- AgentPrune `agents/__init__.py` 改轻量，避免只跑 GSM8K 时导入 wiki/search 等无关依赖。
- 统一 dataset loader 增加 `dataset/` 路径 fallback，以支持 AgentPrune 的目录结构。
- 新增 AgentPrune adapter 和 repo entrypoint：
  - `shared_utils/eval/adapters/agentprune.py`
  - `shared_utils/eval/repo_entrypoints/agentprune_run_one.py`
- AgentPrune + GSM8K + mock + 单 agent + 单 round 跑通。

## 2026-07-09 阶段 10：GDesigner 依赖扫描

完成内容：

- 用户已验证 AgentPrune + vLLM 8003 + GSM8K index 0，输出 `correct=true`。
- 对 GDesigner 做源码 import 扫描。
- 确认原始 `requirements.txt` 是 UTF-16 完整环境导出，包含大量非当前实验链路依赖。
- 新增：
  - `GDesigner/requirements-gdesigner-min.txt`
  - `GDesigner/REQUIREMENTS_SCAN.md`
- 当前未改 GDesigner 运行逻辑，仍处于依赖梳理阶段。

## 2026-07-09 阶段 11：GDesigner mock 单样例

完成内容：

- 本地先同步服务器 `/data/users/zjj/tracer/experiments` 当前进度，避免基于过期文件继续改造。
- GDesigner LLM wrapper 接入 `shared_utils.llm.LLMClient`。
- GDesigner 支持 `GDESIGNER_LLM_CONFIG` 显式指定 LLM 配置。
- GDesigner 支持 `--llm_name` 使用 shared config alias 或 JSON 路径。
- 去除 GDesigner LLM wrapper 对旧 relay、`aiohttp`、`tenacity`、`dotenv` 的依赖。
- GDesigner `gen()` 从空实现改成统一 LLM 同步调用。
- GDesigner `LLMRegistry`、`AgentRegistry`、`PromptSetRegistry` 改成内置 dict registry。
- GDesigner `agents/__init__.py` 改轻量，避免只跑 GSM8K 时导入 wiki/search 等无关依赖。
- GDesigner profile embedding 增加 mock embedding 和 `GDESIGNER_SENTENCE_TRANSFORMER_MODEL` 本地路径环境变量。
- 新增 GDesigner adapter、repo entrypoint 和 resource profile：
  - `shared_utils/eval/adapters/gdesigner.py`
  - `shared_utils/eval/repo_entrypoints/gdesigner_run_one.py`
  - `shared_utils/eval/resources/profiles/gdesigner.json`
- GDesigner + GSM8K + mock + 单 agent + 单 round 跑通。

## 2026-07-09 阶段 12：MOC mock 单样例

完成内容：

- 顶层 `AGENTS.md` 增加 SSH/远端工作区说明，明确权威目录是 `/data/users/zjj/tracer/experiments`，本地目录只作为同步副本或操作缓存。
- MOC LLM wrapper 接入 `shared_utils.llm.LLMClient`。
- MOC 支持 `MOC_LLM_CONFIG` 显式指定 LLM 配置。
- MOC 有显式配置时强制走统一 `GPTChat` wrapper，避免 Qwen/vLLM 模型名被旧 registry 路由到 Ollama。
- MOC profile embedding 增加 mock embedding 和 `MOC_SENTENCE_TRANSFORMER_MODEL` 本地路径环境变量。
- 统一 dataset loader 增加 MOC GSM8K CSV 路径 fallback：
  - `MOC/datasets/test/gsm8k_test_n300.csv`
- 新增 MOC adapter、repo entrypoint 和 resource profile：
  - `shared_utils/eval/adapters/moc.py`
  - `shared_utils/eval/repo_entrypoints/moc_run_one.py`
  - `shared_utils/eval/resources/profiles/moc.json`
- MOC + GSM8K + mock + 单 agent + 单 round 跑通，输出 `raw_answer=["mock llm response"]`。

## 2026-07-09 阶段 13：MOC vLLM 单样例

完成内容：

- 用户运行 MOC vLLM 单样例时发现 8003 返回上下文长度错误：
  - 服务 `max_model_len=2048`
  - MOC wrapper 旧默认 `max_tokens=2000`
  - prompt 至少 49 tokens，合计至少 2049 tokens
- 修复 MOC wrapper，不再把 `max_tokens=None` 覆盖成 `LLM.DEFAULT_MAX_TOKENS=2000`，改为交给 shared LLM config 的 `generation_defaults.max_tokens=512`。
- MOC + GSM8K index 0 + vLLM 8003 + 单 agent + 单 round 跑通：
  - `prediction="291"`
  - `correct=true`

## 2026-07-09 阶段 14：DyLAN mock 单样例

完成内容：

- DyLAN `code/demo/utils.py` 的 LLM 调用接入 `shared_utils.llm.LLMClient`。
- DyLAN 支持 `DYLAN_LLM_CONFIG` 显式指定 LLM 配置；未配置时报错，不默认调用 OpenAI/vLLM。
- DyLAN `code/demo/LLMLP.py` 支持 `rounds=1` 和 `rounds=2` 的早返回路径，保留原有节点激活流程。
- 统一 dataset loader 增加 GSM8K sibling repo fallback，以支持 DyLAN 仓库本身没有 GSM8K 数据文件的情况。
- 新增 DyLAN adapter、repo entrypoint 和 resource profile：
  - `shared_utils/eval/adapters/dylan.py`
  - `shared_utils/eval/repo_entrypoints/dylan_run_one.py`
  - `shared_utils/eval/resources/profiles/dylan.json`
- DyLAN + GSM8K + mock + 单 agent + 单 round 跑通，输出 `raw_answer=["mock llm response"]`。

## 2026-07-09 阶段 15：DyLAN vLLM 单样例

完成内容：

- 修复 DyLAN demo LLM wrapper 不再把旧 `MAX_TOKENS=2048` 传入 `LLMClient.generate()`，避免覆盖 shared config 中的 `generation_defaults.max_tokens=512`。
- DyLAN + GSM8K index 0 + vLLM 8003 + 单 agent + 单 round 跑通：
  - `prediction="18"`
  - `correct=true`

## 2026-07-09 阶段 16：DALA mock 单样例

完成内容：

- 确认 DALA 位于 `Cost-Effective-Communication/src/dala`，不是独立顶层仓库。
- 新增 DALA adapter、repo entrypoint 和 resource profile：
  - `shared_utils/eval/adapters/dala.py`
  - `shared_utils/eval/repo_entrypoints/dala_run_one.py`
  - `shared_utils/eval/resources/profiles/dala.json`
- `shared_utils/eval/scripts/run_single_case.py` 注册 `--repo dala`，repo root 指向 `Cost-Effective-Communication`。
- DALA entrypoint 当前要求显式 shared llm config，不默认调用真实 provider。
- DALA + GSM8K index 0 + mock + 单 agent + 单 round 跑通：
  - `raw_answer=["mock llm response"]`
  - `prediction=null`
  - `correct=null`

## 2026-07-09 阶段 17：DALA shared provider bridge

完成内容：

- 新增 DALA 内部 backend：
  - `Cost-Effective-Communication/src/dala/llm/shared_backend.py`
- DALA `shared` / `shared_utils` backend 统一转调 `shared_utils.llm.LLMClient`。
- DALA provider 选择完全由显式 `--llm-config` 决定，不在 DALA 代码中默认真实 provider。
- 已确认 DALA shared backend 可加载以下配置：
  - `shared_utils/llm_configs/mock_llm.json`
  - `shared_utils/llm_configs/local_vllm_qwen32b_8003.json`
  - `shared_utils/llm_configs/official_openai.json`
  - `shared_utils/llm_configs/private_pool_openai_compatible.json`
  - `shared_utils/llm_configs/local_ollama.json`
- DALA + GSM8K index 0 + vLLM 8003 + 单 agent + 单 round 跑通：
  - `prediction="18"`
  - `correct=true`

## 2026-07-09 阶段 18：轻量实验日志系统

完成内容：

- `shared_utils/eval/scripts/run_single_case.py` 新增可选写盘参数：
  - `--save-run`
  - `--run-type smoke|eval`
  - `--run-id`
  - `--output-root`
- 新增 `shared_utils/eval/run_logging.py`，统一写出：
  - `SCOREBOARD.csv`
  - `case_metrics.jsonl`
  - `run_meta.json`
  - `debug_logs/`
- `SCOREBOARD.csv` 和 `case_metrics.jsonl` 只突出复现评估核心指标：
  - Task Score
  - Input Tokens
  - Output Tokens
  - Comm. Tokens
  - API Cost
  - LLM Calls
  - p50 Latency
  - p95 Latency
- `debug_logs/` 单独保存 stdout、stderr、raw result、error 和 LLM call trace。
- `shared_utils.llm.LLMClient` 支持通过 `SHARED_LLM_TRACE_JSONL` 记录每次 LLM call 的 tokens、latency、API cost 和错误。
- AGP、AgentPrune、GDesigner、MOC、DyLAN、DALA adapter 均已接入可选 debug 目录。
- 已在远端验证 MOC GSM8K index 0 mock smoke：

```bash
cd /data/users/zjj/tracer/experiments
PYTHONPATH=. python shared_utils/eval/scripts/run_single_case.py \
  --repo moc \
  --dataset gsm8k \
  --index 0 \
  --llm-config shared_utils/llm_configs/mock_llm.json \
  --agent-nums 1 \
  --num-rounds 1 \
  --max-time 30 \
  --gpu-policy auto \
  --save-run \
  --run-type smoke \
  --run-id test_logging_moc
```

验证输出：

- `outputs/smoke_runs/test_logging_moc/SCOREBOARD.csv`
- `outputs/smoke_runs/test_logging_moc/case_metrics.jsonl`
- `outputs/smoke_runs/test_logging_moc/run_meta.json`
- `outputs/smoke_runs/test_logging_moc/debug_logs/llm_calls/000000.jsonl`

## 2026-07-11 阶段 19：统一 full eval 与六数据集

完成内容：

- `run_full_eval.py` 支持六仓库和六个 canonical 数据集。
- 支持 `--limit`、`--start-index`、`--sample-percent`、`--output-jsonl`、进度显示和错误继续。
- 共享数据目录补齐：MMLU、MMLU-Pro、GSM8K、MATH-500、HotpotQA、HumanEval+。
- 运行目录统一写出 suite scoreboard、case metrics、errors、run metadata 和 debug logs。

## 2026-07-11 阶段 20：10% 运行中断

运行：

```text
outputs/eval_runs/20260711-083525_eval_all_all_local-vllm-qwen32b-8003_a4_r3
```

参数为六仓库 × 六数据集、4 agents、3 rounds、10% sample。计划 14,238 个 case，不是真正完整全量。

服务器重启前已尝试 11,536 个，全部在工程层报错；剩余 2,702 个没有运行。`run_meta.json` 没有完成时间且保持 `status=running`，最后记录在 GDesigner/HotpotQA index 428 附近。

错误分类：

- 5,188：adapter 依赖的系统 `/tmp` 路径不存在。
- 4,946：4 agents 错误使用 `DirectAnswer` 单节点 graph mask。
- 1,402：DALA 连接 vLLM 8003 被拒绝。

因此该目录不能作为模型效果结果，也不应原地续跑。

## 2026-07-14 阶段 21：服务器重装后恢复

完成内容：

- SSH key 更新后重新确认权威工作区仍为 `/data/users/zjj/tracer/experiments`。
- 当前 hostname 变为 `ubuntu-Rack-Server`。
- 确认六个仓库的 `.conda_env` 和共享数据仍在 `/data`。
- 确认 `/data` 有充足空间，GPU 5/6/7 可用于本次恢复；其他 GPU 有现存任务。
- 确认 Qwen2.5-32B snapshot 位于 `/data/hf_models/hub_cache/`。

## 2026-07-14 阶段 22：多智能体拓扑和临时目录修复

完成内容：

- 新增共享 `resolve_graph_mode()`：
  - 1 agent 的 auto -> `DirectAnswer`
  - 多 agent 的 auto -> `FullConnected`
  - `DirectAnswer + agent_nums>1` 明确报错
- AGP、AgentPrune、GDesigner 的 `FullConnected` 显式构造 N×N masks。
- 六个 adapter 默认 mode 改为 `auto`。
- `run_single_case.py`、`run_full_eval.py`、`run_full_experiment.py` 暴露并传递统一 mode。
- 六个 adapter 的临时 case 目录从系统 `/tmp` 迁移到 `outputs/tmp`，支持 `SHARED_EVAL_TMPDIR` 覆盖。

## 2026-07-14 阶段 23：默认 preflight

完成内容：

- `run_full_eval.py` 在正式套件前，对每个实际计划的 repo/dataset 组合先运行一个 case。
- 输出 `preflight/preflight_results.jsonl`、`preflight/summary.json` 和独立 debug logs。
- 任一 preflight 失败时，suite 标记 `preflight_failed` 并且不启动正式批次。
- 支持显式 `--skip-preflight`。
- 未实现运行时熔断；正式批次仍默认记录单 case 错误并继续，除非显式 `--fail-fast`。

## 2026-07-14 阶段 24：Embedding 恢复与进程退出修复

完成内容：

- 服务器无法稳定连接 Hugging Face，下载并部署完整模型到：

```text
/data/users/zjj/tracer/models/all-MiniLM-L6-v2
```

- AGP、GDesigner、MOC profile 更新为该稳定路径。
- 用 GDesigner 环境实际加载并 encode，验证输出 384 维 embedding。
- 真实 AGP 4-agent 测试发现 GPU embedding 会在正确写出 `result.json` 后卡在 PyTorch/CUDA 线程退出。
- 三个仓库的 `gpu-policy=auto` 改为 CPU embedding；LLM 继续通过 HTTP 使用 vLLM。
- AGP 重跑正常退出且 `prediction=18`、`correct=true`。

## 2026-07-14 阶段 25：vLLM 重新部署

完成内容：

- 使用 `/data/conda/envs/agentlab` 的 vLLM 0.19.0。
- GPU 6/7、tensor parallel 2、port 8003、max model len 2048。
- 首次启动因系统 `libstdc++` 缺少 `CXXABI_1.3.15` 失败。
- 将 `/data/conda/envs/agentlab/lib` 加入 `LD_LIBRARY_PATH` 后启动成功。
- `/health` 和 `/v1/models` 均返回 HTTP 200。
- 日志和 PID 文件：

```text
outputs/vllm/qwen2.5-32b-8003.log
outputs/vllm/qwen2.5-32b-8003.pid
```

## 2026-07-14 阶段 26：六仓库多智能体验证

统一参数：GSM8K index 0、4 agents、1 round、`mode=auto -> FullConnected`。

Mock：

- 六仓库逐一通过。
- suite preflight 6/6 passed，main 6/6 completed。
- 结果：`outputs/codex_tests/smoke_runs/20260714_preflight_multiagent_mock`。

vLLM：

- AgentPrune、AGP、DALA、GDesigner、MOC 首轮通过。
- DyLAN 首轮回答在 256 tokens 被截断，解析器误取中间数字 `4`。
- 将 GSM8K/MATH-500 上限提高为 512 后，DyLAN 重跑得到 `18`。
- 最终 suite preflight 6/6 passed，main 6/6 completed，六仓库均 `correct=true`。
- 结果：`outputs/codex_tests/smoke_runs/20260714_preflight_multiagent_vllm`。

## 2026-07-14 阶段 27：固定样例数批量入口

完成内容：

- 顶层 `run_full_experiment.py` 新增 `--samples-per-dataset N`，并保留 `--limit N` 别名。
- 固定样例数按每个 repo/dataset 组合独立应用；例如六仓库 × 六数据集、每组合 100 条，共计划 3600 个 case。
- 固定上限与 `--percent` / `--sample-percent` 使用 argparse 互斥组，避免两种选择规则叠加。
- 远端 dry-run 已验证 36 个组合均选择 index 0..99，`total_cases=3600`。

## 2026-07-22 阶段 28：断点续跑与 OpenAI 余额安全暂停

完成内容：

- `run_full_eval.py` 新增 `--resume <suite_dir>` 和 `--retry-errors`。
- `run_full_experiment.py --resume <suite_dir>` 可从 `run_meta.json` 恢复原始参数，调用方无需重写整条命令。
- 每个 case 完成后写组合级 `checkpoint.json`；成功结果先原子写 `cases/<index>.json`，再追加终态 metric。
- `run_meta.json`、`checkpoint.json`、scoreboard 改为原子替换；JSONL 追加执行 `fsync`，恢复时截去最后一条无效尾部残片并记录 `recovery_events.jsonl`。
- suite 级 `case_metrics.jsonl` 可从组合级权威日志重建，避免中断发生在两次追加之间导致数据缺口。
- 增加 quota 分类：`insufficient_quota`、余额/credits 耗尽触发 `paused_quota` 和退出码 75；普通 `rate_limit_exceeded` 不触发暂停。
- quota 触发的当前 case 不写成终态 error，充值恢复后会重试；此前完成 case 自动跳过。
- resume 校验 repo、dataset、LLM config、agents、rounds、mode 和选中 indexes，防止不同实验混写。
- 新增 `shared_utils/test/test_eval_resume.py`，覆盖 quota/rate-limit 分类、API key 脱敏、截断 JSONL 和暂停后恢复。
- 远端 mock CLI 验证：恢复不重复执行已完成 case，也不重复首次显式跳过的 preflight。
