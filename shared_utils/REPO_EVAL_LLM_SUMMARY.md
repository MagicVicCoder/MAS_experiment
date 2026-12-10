# 仓库评估与 LLM 接口梳理

文档更新时间：2026-07-09

本文件保留为兼容入口。后续所有方向性文档、状态记录和下一步计划统一维护在：

```text
shared_utils/docs/
```

请优先阅读：

1. `shared_utils/docs/00_HANDOFF.md`
2. `shared_utils/docs/01_TIMELINE.md`
3. `shared_utils/docs/02_ARCHITECTURE.md`
4. `shared_utils/docs/03_REPO_STATUS.md`
5. `shared_utils/docs/04_AGP_STATUS.md`
6. `shared_utils/docs/05_DATASETS.md`
7. `shared_utils/docs/06_NEXT_STEPS.md`

当前关键结论：

- 仓库作为黑箱：输入题目，输出答案。
- 控制层不直接 import 仓库代码。
- 每个仓库使用自己的 `./.conda_env`。
- 统一评估层通过 subprocess 调用仓库环境中的 repo entrypoint。
- 每个仓库内部 LLM wrapper 逐步改为调用 `shared_utils.llm.LLMClient`。
- AGP 已完成单轮 GSM8K mock 跑通。

