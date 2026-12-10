# Repository Status

文档更新时间：2026-07-14

## 总览

| 仓库 | 统一 LLM | Subprocess 评估 | 4-agent mock | 4-agent vLLM | 当前注意点 |
| --- | --- | --- | --- | --- | --- |
| `AgentPrune` | 已接入 | 已接入 | 通过 | `18`, correct | 多智能体必须使用 FullConnected |
| `AGP` | 已接入 | 已接入 | 通过 | `18`, correct | auto 使用 CPU embedding |
| `DALA` / `Cost-Effective-Communication` | shared backend | 已接入 | 通过 | `18`, correct | vLLM 不可用时会直接 connection refused |
| `DyLAN` | demo 路径已接入 | 已接入 | 通过 | `18`, correct | 数学 max tokens 已提高到 512 |
| `GDesigner` | 已接入 | 已接入 | 通过 | `18`, correct | auto 使用 CPU embedding |
| `MOC` | 已接入 | 已接入 | 通过 | `18`, correct | auto 使用 CPU embedding |

验证统一使用 GSM8K index 0、4 agents、1 round、`mode=auto -> FullConnected`。

## 套件验证

Mock：

```text
outputs/codex_tests/smoke_runs/20260714_preflight_multiagent_mock
preflight 6/6 passed
main 6/6 completed
```

vLLM：

```text
outputs/codex_tests/smoke_runs/20260714_preflight_multiagent_vllm
preflight 6/6 passed
main 6/6 completed
failed 0
```

## 共享修复状态

- AGP、AgentPrune、GDesigner 已修复 N-agent FullConnected mask 构造。
- 六个 adapter 已改用 `outputs/tmp`。
- 六个 adapter 默认 mode 为 `auto`。
- 六仓库均纳入 `run_full_eval.py` 和默认 preflight。
- AGP、GDesigner、MOC 使用稳定本地 embedding 路径，并在 auto 策略下使用 CPU。
- DyLAN 不再因 256-token 截断而把中间数字解析为最终答案。

## 尚未声称完成

- 目前通过的是 GSM8K 单样例多智能体基线，不等于六仓库 × 六数据集全部兼容。
- 2026-07-11 的 10% 运行不可作为性能或准确率结果，因为所有已尝试 case 都在工程层失败。
- 尚未实现批次断点续跑。
- vLLM 尚未做成跨重启自动恢复的服务。
