# Documentation Index

文档更新时间：2026-07-22

本目录是 TRACER experiments 的唯一交接和方向性文档源。远端权威工作区为 `/data/users/zjj/tracer/experiments`。

## 阅读顺序

1. `00_HANDOFF.md`：当前环境、完成状态、验证结果和关键命令。
2. `01_TIMELINE.md`：按时间记录实现、故障和修复过程。
3. `02_ARCHITECTURE.md`：控制层、adapter、repo entrypoint、资源和 preflight 边界。
4. `03_REPO_STATUS.md`：六个仓库的当前状态。
5. `04_AGP_STATUS.md`：AGP 专项状态及多智能体修复。
6. `05_DATASETS.md`：统一数据集位置、格式和当前数量。
7. `06_NEXT_STEPS.md`：从当前稳定基线继续推进的任务。
8. `07_OPENAI_API.md`：官方 OpenAI API 密钥、计价、审计日志和运行命令。

## 2026-07-14 稳定基线

- 六仓库均完成统一 LLM 和 subprocess 评估接入。
- `--mode auto` 在 4 智能体时统一解析为 `FullConnected`。
- 所有 adapter 使用 `outputs/tmp`，不依赖系统 `/tmp`。
- `run_full_eval.py` 默认执行每个 repo/dataset 一个样例的 preflight，不使用运行中熔断。
- 六仓库的 4 智能体、1 轮 mock 与 vLLM 套件均通过。
- vLLM 当前在 GPU 6/7 提供 Qwen2.5-32B，端口 8003。
- AGP/GDesigner/MOC 使用稳定本地 embedding 路径，并在 auto 策略下用 CPU embedding。
- full eval 每个 case 后持久化原子检查点，支持 `--resume <suite_dir>` 跳过已保存 case。
- OpenAI `insufficient_quota`/余额耗尽会把 suite 标记为 `paused_quota` 并以退出码 75 安全暂停；充值后可原目录恢复。

关键结果目录：

```text
outputs/codex_tests/smoke_runs/20260714_preflight_multiagent_mock
outputs/codex_tests/smoke_runs/20260714_preflight_multiagent_vllm
```
