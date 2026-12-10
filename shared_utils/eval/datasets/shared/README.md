# Shared Evaluation Datasets

Runtime evaluation reads only this shared dataset root. Repository-private
dataset directories are not used as fallbacks.

Expected layout:

```text
shared_utils/eval/datasets/shared/
  gsm8k/test.jsonl
  mmlu/test.jsonl
  mmlu_pro/test.jsonl
  math500/test.jsonl
  hotpotqa/test.json
  humaneval_plus/test.jsonl
```

Supported dataset names:

- `gsm8k`
- `mmlu`
- `mmlu_pro` (`mmlu-pro` alias)
- `math500` (`MATH-500`, `math-500` aliases)
- `hotpotqa` (`HotpotQA`, `hotpot_qa` aliases)
- `humaneval_plus` (`HumanEval+`, `humaneval` aliases)

Current remote record counts (verified 2026-07-14):

- `gsm8k`: 1,319
- `mmlu`: 14,042
- `mmlu_pro`: 280
- `math500`: 500
- `hotpotqa`: 7,405
- `humaneval_plus`: 164

All canonical dataset files are currently present. If a server rebuild removes
one, restore it manually under this shared root; never add repository-private
fallbacks to the loader or download data from an adapter.

The single-case runner accepts `--data-root` if an alternate shared root is
needed, but that root must still contain the same dataset layout.
