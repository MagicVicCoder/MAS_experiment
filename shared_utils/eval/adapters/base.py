"""Base adapter types."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import string
import subprocess
import tempfile
from typing import Any, Iterator, Protocol

from shared_utils.eval.datasets import EvalRecord


@dataclass
class SingleCaseResult:
    repo: str
    dataset: str
    index: int
    input: dict[str, Any]
    target: str
    raw_answer: Any
    prediction: str | None = None
    correct: bool | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class RepoAdapter(Protocol):
    repo_name: str

    async def run_single_case(self, record: EvalRecord, **kwargs: Any) -> SingleCaseResult:
        ...


def resolve_graph_mode(mode: str, agent_nums: int) -> str:
    """Resolve the shared graph mode while preserving DirectAnswer semantics."""
    if agent_nums < 1:
        raise ValueError("agent_nums must be >= 1")
    if mode == "auto":
        return "DirectAnswer" if agent_nums == 1 else "MethodDefault"
    if mode == "DirectAnswer" and agent_nums != 1:
        raise ValueError("DirectAnswer is a single-agent baseline; use FullConnected for agent_nums > 1")
    if mode not in {"DirectAnswer", "FullConnected", "MethodDefault"}:
        raise ValueError(f"Unsupported shared graph mode {mode!r}")
    return mode


@contextmanager
def temporary_case_directory(experiments_root: str | Path, *, prefix: str) -> Iterator[Path]:
    """Create per-case files on the persistent experiment volume, not system /tmp."""
    configured_root = os.environ.get("SHARED_EVAL_TMPDIR")
    temp_root = (
        Path(configured_root).expanduser()
        if configured_root
        else Path(experiments_root) / "outputs" / "tmp"
    )
    temp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=prefix, dir=temp_root) as tmpdir:
        yield Path(tmpdir)


async def run_repo_subprocess(
    command: list[str],
    *,
    env: dict[str, str],
    timeout: int,
    temp_dir: str | Path,
) -> tuple[int | None, str, str, bool]:
    """Run a repo entrypoint without PIPE EOF hangs from PyTorch descendants."""
    return await asyncio.to_thread(
        _run_repo_subprocess_sync,
        command,
        env=env,
        timeout=timeout,
        temp_dir=temp_dir,
    )


def _run_repo_subprocess_sync(
    command: list[str],
    *,
    env: dict[str, str],
    timeout: int,
    temp_dir: str | Path,
) -> tuple[int | None, str, str, bool]:
    temp_dir = Path(temp_dir)
    stdout_path = temp_dir / "subprocess.stdout.log"
    stderr_path = temp_dir / "subprocess.stderr.log"
    wrapped_command = [
        "timeout",
        "--signal=TERM",
        "--kill-after=10s",
        f"{timeout}s",
        *command,
    ]
    with stdout_path.open("wb") as stdout_file, stderr_path.open("wb") as stderr_file:
        process = subprocess.Popen(
            wrapped_command,
            stdout=stdout_file,
            stderr=stderr_file,
            env=env,
            start_new_session=True,
        )
        _, status = os.waitpid(process.pid, 0)
        process.returncode = os.waitstatus_to_exitcode(status)

    stdout_text = stdout_path.read_text(encoding="utf-8", errors="replace")
    stderr_text = stderr_path.read_text(encoding="utf-8", errors="replace")
    timed_out = process.returncode in {124, 137}
    return process.returncode, stdout_text, stderr_text, timed_out


def extract_prediction(dataset: str, raw_answer: Any) -> str | None:
    answer = raw_answer[0] if isinstance(raw_answer, list) and raw_answer else raw_answer
    if answer is None:
        return None
    raw_text = str(answer)
    answer_text = raw_text.strip()

    if dataset == "humaneval_plus":
        # A completion can start with an indented function body.  Removing its
        # leading whitespace makes otherwise valid Python fail EvalPlus.
        blocks = re.findall(r"```(?:python)?[ \t]*\r?\n(.*?)```", raw_text, re.DOTALL)
        return blocks[-1].rstrip() if blocks else raw_text.rstrip()
    if dataset in {"mmlu", "mmlu_pro"}:
        letters = "A-D" if dataset == "mmlu" else "A-J"
        matches = re.findall(r"(?:final\s+answer|answer)\s*(?:is|:)\s*\(?(["+letters+r"])\)?\b", answer_text, re.I)
        if matches: return matches[-1].upper()
        match = re.fullmatch(r"\s*\(?(["+letters+r"])\)?[.\s]*", answer_text, re.I)
        return match.group(1).upper() if match else None
    if dataset == "math500":
        from shared_utils.eval.math_scoring import extract_answer
        return extract_answer(answer_text)
    if dataset == "gsm8k":
        match = re.findall(r"-?\d+(?:\.\d+)?", answer_text.replace(",", ""))
        return match[-1].rstrip(".") if match else None
    if dataset == "hotpotqa":
        return _normalize_hotpot_answer(answer_text)
    return answer_text


def prediction_is_correct(dataset: str, prediction: str | None, target: str) -> bool | None:
    if dataset == "humaneval_plus":
        return None  # pending EvalPlus; never use presence of `return` as correctness
    if prediction is None:
        return False
    if dataset == "math500":
        from shared_utils.eval.math_scoring import equivalent
        return equivalent(prediction,target)
    if dataset == "gsm8k":
        from decimal import Decimal,InvalidOperation
        try: return Decimal(prediction)==Decimal(target)
        except InvalidOperation: return False
    if dataset == "hotpotqa":
        from shared_utils.eval.scoring import hotpot_scores
        return bool(hotpot_scores(prediction, target)["em"])
    return prediction == target


def configure_case_debug_env(
    env: dict[str, str],
    debug_dir: str | Path | None,
    record: EvalRecord,
) -> None:
    if not debug_dir:
        return
    env["SHARED_LLM_TRACE_JSONL"] = str(_debug_path(debug_dir, "llm_calls", record, ".jsonl"))


def write_case_debug_artifacts(
    debug_dir: str | Path | None,
    record: EvalRecord,
    *,
    stdout_text: str = "",
    stderr_text: str = "",
    payload: MappingLike | None = None,
    error: MappingLike | None = None,
) -> None:
    if not debug_dir:
        return
    _write_text(_debug_path(debug_dir, "stdout", record, ".log"), stdout_text)
    _write_text(_debug_path(debug_dir, "stderr", record, ".log"), stderr_text)
    if payload is not None:
        _write_json(_debug_path(debug_dir, "raw_results", record, ".json"), payload)
    if error is not None:
        _write_json(_debug_path(debug_dir, "errors", record, ".json"), error)


MappingLike = dict[str, Any]


def _debug_path(debug_dir: str | Path, name: str, record: EvalRecord, suffix: str) -> Path:
    return Path(debug_dir) / name / f"{record.index:06d}{suffix}"


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text or "", encoding="utf-8")


def _write_json(path: Path, payload: MappingLike) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _normalize_text(text: str) -> str:
    return " ".join(text.lower().strip().split())


def _normalize_hotpot_answer(text: str) -> str:
    text = str(text).strip()
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines:
        text = lines[-1]
    text = re.sub(
        r"^(?:the\s+)?(?:final\s+)?answer\s*(?:is|:)\s*",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = text.strip().strip(string.punctuation).strip()
    return _normalize_text(text)
