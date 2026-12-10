# Datasets

文档更新时间：2026-07-14

## 统一数据入口

评测运行时只能读取同一个共享数据根目录：

```text
shared_utils/eval/datasets/shared/
```

`shared_utils/eval/datasets/loader.py` 不再扫描或兜底任何仓库私有数据目录，例如
`AGP/datasets`、`AgentPrune/dataset`、`MOC/datasets` 等。后续如果要使用某个仓库已有
数据，也必须先整理/复制到共享目录；实际评测只读共享目录。

可通过 `run_single_case.py --data-root <path>` 指定另一个共享根目录，但目录结构必须一致。

## 统一样本格式

loader 输出：

```python
EvalRecord(
    dataset="gsm8k",
    index=0,
    input={"task": "..."},
    target="18",
    metadata={...},
)
```

统一评估层只向仓库传递 `record.input`。仓库作为黑箱输出 raw answer 后，由统一 adapter/evaluator
负责抽取 prediction 和评分。

## 支持的数据集名称

| canonical 名称 | 常用别名 | 期望文件 |
| --- | --- | --- |
| `mmlu` | `MMLU` | `shared_utils/eval/datasets/shared/mmlu/test.jsonl` |
| `mmlu_pro` | `MMLU-Pro`, `mmlu-pro` | `shared_utils/eval/datasets/shared/mmlu_pro/test.jsonl` |
| `gsm8k` | `GSM8K` | `shared_utils/eval/datasets/shared/gsm8k/test.jsonl` |
| `math500` | `MATH-500`, `math-500` | `shared_utils/eval/datasets/shared/math500/test.jsonl` |
| `hotpotqa` | `HotpotQA`, `hotpot_qa` | `shared_utils/eval/datasets/shared/hotpotqa/test.json` 或 `test.jsonl` |
| `humaneval_plus` | `HumanEval+`, `humaneval` | `shared_utils/eval/datasets/shared/humaneval_plus/test.jsonl` |

## 当前共享目录状态

远端 `/data/users/zjj/tracer/experiments` 当前已整理：

| 数据集 | 当前数量 | 状态 |
| --- | ---: | --- |
| `gsm8k` | 1319 | 已可读 |
| `mmlu` | 14042 | 已可读 |
| `mmlu_pro` | 280 | 已可读 |
| `humaneval_plus` | 164 | 已可读 |
| `math500` | 500 | 已可读 |
| `hotpotqa` | 7405 | 已可读 |

六个 canonical 数据集当前都已存在。数量以统一 loader 实际读取为准，不用 `wc -l` 判断 JSON 数组或末行无换行的 JSONL。

## 当前验证边界

- 2026-07-14 的六仓库多智能体 smoke 只验证了 GSM8K index 0。
- 数据文件存在不代表每个 repo entrypoint 都已兼容该 dataset 的 prompt、answer extraction 和 scorer。
- 下一步应先用 mock 对六仓库 × 六数据集运行每组合 1 条的 preflight，再扩大样本。
- 不要把下载逻辑放进仓库 adapter，也不要让 loader 访问仓库私有数据目录。
