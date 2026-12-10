"""Unified dataset loading for cross-repository evaluation.

Evaluation data must come from one shared dataset root. This module
intentionally does not fall back to any repository-private dataset path.
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable


SUPPORTED_DATASETS = (
    "mmlu",
    "mmlu_pro",
    "gsm8k",
    "math500",
    "hotpotqa",
    "humaneval_plus",
)

DATASET_ALIASES = {
    "mmlu": "mmlu",
    "mmlu-pro": "mmlu_pro",
    "mmlu_pro": "mmlu_pro",
    "mmlupro": "mmlu_pro",
    "gsm8k": "gsm8k",
    "math-500": "math500",
    "math_500": "math500",
    "math500": "math500",
    "hotpotqa": "hotpotqa",
    "hotpot_qa": "hotpotqa",
    "hotpot-qa": "hotpotqa",
    "humaneval+": "humaneval_plus",
    "humaneval_plus": "humaneval_plus",
    "humaneval-plus": "humaneval_plus",
    "humaneval": "humaneval_plus",
}


@dataclass(frozen=True)
class EvalRecord:
    dataset: str
    index: int
    input: dict[str, Any]
    target: str
    metadata: dict[str, Any] = field(default_factory=dict)


def canonical_dataset_name(dataset: str) -> str:
    key = dataset.strip().lower()
    try:
        return DATASET_ALIASES[key]
    except KeyError as exc:
        supported = ", ".join(SUPPORTED_DATASETS)
        raise ValueError(f"Unsupported dataset {dataset!r}; supported: {supported}") from exc


def default_data_root(*, repo_root: str | Path) -> Path:
    experiments_root = Path(repo_root).resolve().parent
    return experiments_root / "shared_utils" / "eval" / "datasets" / "shared"


def load_eval_record(
    dataset: str,
    index: int,
    *,
    repo_root: str | Path,
    data_root: str | Path | None = None,
) -> EvalRecord:
    records = load_eval_records(dataset, repo_root=repo_root, data_root=data_root)
    if index < 0 or index >= len(records):
        raise IndexError(f"{canonical_dataset_name(dataset)} index {index} out of range 0..{len(records)-1}")
    return records[index]


def load_eval_records(
    dataset: str,
    *,
    repo_root: str | Path,
    data_root: str | Path | None = None,
) -> list[EvalRecord]:
    dataset = canonical_dataset_name(dataset)
    root = Path(data_root).resolve() if data_root else default_data_root(repo_root=repo_root)

    if dataset == "gsm8k":
        return _load_gsm8k(root)
    if dataset == "math500":
        return _load_math500(root)
    if dataset == "mmlu":
        return _load_mmlu(root)
    if dataset == "mmlu_pro":
        return _load_mmlu_pro(root)
    if dataset == "hotpotqa":
        return _load_hotpotqa(root)
    if dataset == "humaneval_plus":
        return _load_humaneval_plus(root)
    raise AssertionError(f"Unhandled canonical dataset {dataset!r}")


def _dataset_file(root: Path, dataset: str) -> Path:
    base = root / dataset
    for name in ("test.jsonl", "test.csv", "test.json"):
        path = base / name
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Missing shared dataset file for {dataset!r}. Expected one of: "
        f"{base / 'test.jsonl'}, {base / 'test.csv'}, {base / 'test.json'}. "
        "Prepare data under shared_utils/eval/datasets/shared; repository-private "
        "dataset directories are intentionally not used."
    )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _read_records(path: Path) -> list[dict[str, Any]]:
    if path.suffix == ".jsonl":
        return _read_jsonl(path)
    if path.suffix == ".json":
        rows = _read_json(path)
        if not isinstance(rows, list):
            raise ValueError(f"Expected a JSON list in {path}")
        return rows
    if path.suffix == ".csv":
        return _read_csv(path)
    raise ValueError(f"Unsupported shared dataset file extension: {path}")


def _clean_number(value: Any) -> str:
    text = str(value).split("####")[-1].replace(",", "").strip()
    numbers = re.findall(r"-?\d+(?:\.\d+)?", text)
    if not numbers:
        return text
    number = numbers[-1].rstrip(".")
    try:
        parsed = float(number)
    except ValueError:
        return number
    if parsed == int(parsed):
        return str(int(parsed))
    return str(parsed)


def _option_text(options: dict[str, Any] | list[Any], labels: Iterable[str]) -> str:
    lines = []
    if isinstance(options, dict):
        for label in labels:
            if label in options and str(options[label]).strip():
                lines.append(f"Option {label}: {options[label]}")
    else:
        for label, value in zip(labels, options):
            if str(value).strip():
                lines.append(f"Option {label}: {value}")
    return "\n".join(lines)


def _row_options(row: dict[str, Any], labels: Iterable[str]) -> dict[str, Any]:
    if isinstance(row.get("options"), dict):
        return dict(row["options"])
    if isinstance(row.get("options"), list):
        return {label: value for label, value in zip(labels, row["options"])}
    return {label: row.get(label, "") for label in labels if row.get(label, "") != ""}


def _load_gsm8k(root: Path) -> list[EvalRecord]:
    path = _dataset_file(root, "gsm8k")
    rows = _read_records(path)
    records = []
    for index, row in enumerate(rows):
        question = row.get("question") or row.get("problem") or row.get("prompt")
        if question is None:
            raise KeyError(f"{path}:{index} missing question/problem/prompt")
        answer = row.get("answer") or row.get("target")
        records.append(
            EvalRecord(
                dataset="gsm8k",
                index=index,
                input={"task": str(question)},
                target=_clean_number(answer),
                metadata={"source_path": str(path), "raw": row},
            )
        )
    return records


def _load_math500(root: Path) -> list[EvalRecord]:
    path = _dataset_file(root, "math500")
    rows = _read_records(path)
    records = []
    for index, row in enumerate(rows):
        problem = row.get("problem") or row.get("question") or row.get("prompt")
        if problem is None:
            raise KeyError(f"{path}:{index} missing problem/question/prompt")
        answer = row.get("answer") or row.get("target")
        records.append(
            EvalRecord(
                dataset="math500",
                index=index,
                input={"task": str(problem)},
                target=_clean_number(answer),
                metadata={"source_path": str(path), "raw": row},
            )
        )
    return records


def _load_mmlu(root: Path) -> list[EvalRecord]:
    path = _dataset_file(root, "mmlu")
    rows = _read_records(path)
    labels = ("A", "B", "C", "D")
    records = []
    for index, row in enumerate(rows):
        question = row.get("question")
        if question is None:
            raise KeyError(f"{path}:{index} missing question")
        options = _row_options(row, labels)
        task = f"{question}\n{_option_text(options, labels)}"
        target = row.get("answer") or row.get("correct_answer") or row.get("target")
        records.append(
            EvalRecord(
                dataset="mmlu",
                index=index,
                input={"task": task, "options": options},
                target=str(target).strip().upper(),
                metadata={"source_path": str(path), "subject": row.get("subject"), "raw": row},
            )
        )
    return records


def _load_mmlu_pro(root: Path) -> list[EvalRecord]:
    path = _dataset_file(root, "mmlu_pro")
    rows = _read_records(path)
    labels = tuple("ABCDEFGHIJ")
    records = []
    for index, row in enumerate(rows):
        question = row.get("question")
        if question is None:
            raise KeyError(f"{path}:{index} missing question")
        options = _row_options(row, labels)
        task = f"{question}\n{_option_text(options, labels)}"
        target = row.get("answer") or row.get("correct_answer") or row.get("target")
        records.append(
            EvalRecord(
                dataset="mmlu_pro",
                index=index,
                input={"task": task, "options": options},
                target=str(target).strip().upper(),
                metadata={
                    "source_path": str(path),
                    "question_id": row.get("question_id"),
                    "category": row.get("category"),
                    "raw": row,
                },
            )
        )
    return records


def _format_hotpot_context(context: Any) -> str:
    if not context:
        return ""
    lines = []
    if isinstance(context, dict) and isinstance(context.get("title"), list):
        titles = context.get("title") or []
        sentence_groups = context.get("sentences") or context.get("text") or []
        iterable = zip(titles, sentence_groups)
    elif isinstance(context, dict):
        iterable = context.items()
    else:
        iterable = context
    for item in iterable:
        if isinstance(item, tuple):
            title, sentences = item
        elif isinstance(item, list) and len(item) >= 2:
            title, sentences = item[0], item[1]
        elif isinstance(item, dict):
            title = item.get("title", "")
            sentences = item.get("sentences") or item.get("text") or []
        else:
            continue
        if isinstance(sentences, str):
            text = sentences
        else:
            text = " ".join(str(sentence) for sentence in sentences)
        lines.append(f"{title}: {text}".strip())
    return "\n".join(lines)


def _load_hotpotqa(root: Path) -> list[EvalRecord]:
    path = _dataset_file(root, "hotpotqa")
    rows = _read_records(path)
    records = []
    for index, row in enumerate(rows):
        question = row.get("question")
        if question is None:
            raise KeyError(f"{path}:{index} missing question")
        context = _format_hotpot_context(row.get("context"))
        task = f"Question: {question}"
        if context:
            task = f"{task}\n\nContext:\n{context}"
        target = row.get("answer") or row.get("target")
        records.append(
            EvalRecord(
                dataset="hotpotqa",
                index=index,
                input={"task": task, "question": question, "context": row.get("context")},
                target=str(target).strip(),
                metadata={"source_path": str(path), "id": row.get("_id") or row.get("id"), "raw": row},
            )
        )
    return records


def _load_humaneval_plus(root: Path) -> list[EvalRecord]:
    path = _dataset_file(root, "humaneval_plus")
    rows = _read_records(path)
    records = []
    for index, row in enumerate(rows):
        prompt = row.get("prompt")
        if prompt is None:
            raise KeyError(f"{path}:{index} missing prompt")
        records.append(
            EvalRecord(
                dataset="humaneval_plus",
                index=index,
                input={"task": prompt},
                target=row.get("test", ""),
                metadata={
                    "source_path": str(path),
                    "name": row.get("name") or row.get("task_id"),
                    "entry_point": row.get("entry_point"),
                    "test": row.get("test"),
                    "raw": row,
                },
            )
        )
    return records
