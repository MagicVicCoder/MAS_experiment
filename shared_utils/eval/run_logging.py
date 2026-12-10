"""Lightweight file outputs for smoke and eval runs."""

from __future__ import annotations

import csv
import io
import json
import math
import os
import re
import socket
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from shared_utils.eval.adapters.base import SingleCaseResult


SCOREBOARD_FIELDS = [
    "run_id",
    "run_type",
    "repo",
    "dataset",
    "model",
    "response_models",
    "agent_nums",
    "num_rounds",
    "total_cases",
    "completed_cases",
    "failed_cases",
    "scored_cases",
    "correct_cases",
    "wrong_cases",
    "unscored_cases",
    "accuracy",
    "hotpotqa_em",
    "hotpotqa_f1",
    "task_score",
    "input_tokens",
    "cached_input_tokens",
    "cache_write_input_tokens",
    "output_tokens",
    "reasoning_tokens",
    "total_tokens",
    "comm_tokens",
    "api_input_cost_usd",
    "api_cached_input_cost_usd",
    "api_cache_write_cost_usd",
    "api_output_cost_usd",
    "api_cost_usd",
    "llm_calls",
    "failed_llm_calls",
    "http_attempts",
    "pricing_missing_calls",
    "p50_latency_ms",
    "p95_latency_ms",
    "elapsed_sec",
]

CASE_FIELDS = [
    "run_id",
    "run_type",
    "repo",
    "dataset",
    "index",
    "status",
    "error_type",
    "error_message",
    "task_score",
    "input_tokens",
    "cached_input_tokens",
    "cache_write_input_tokens",
    "output_tokens",
    "reasoning_tokens",
    "total_tokens",
    "comm_tokens",
    "response_models",
    "api_input_cost_usd",
    "api_cached_input_cost_usd",
    "api_cache_write_cost_usd",
    "api_output_cost_usd",
    "api_cost_usd",
    "llm_calls",
    "failed_llm_calls",
    "http_attempts",
    "pricing_missing_calls",
    "p50_latency_ms",
    "p95_latency_ms",
    "elapsed_sec",
]


def make_run_id(
    *,
    run_type: str,
    repo: str,
    dataset: str,
    model_alias: str,
    agent_nums: int,
    num_rounds: int,
    index: int | None = None,
) -> str:
    timestamp = time.strftime("%Y%m%d-%H%M%S", time.localtime())
    parts = [
        timestamp,
        _slug(run_type),
        _slug(repo),
        _slug(dataset),
        _slug(model_alias),
        f"a{agent_nums}",
        f"r{num_rounds}",
    ]
    if index is not None:
        parts.append(f"idx{index}")
    return "_".join(parts)


def run_dir_for(output_root: str | Path, run_type: str, run_id: str) -> Path:
    group = "smoke_runs" if run_type == "smoke" else "eval_runs"
    return Path(output_root) / group / run_id


def model_alias_from_config(llm_config: str | None) -> str:
    if not llm_config:
        return "no_llm_config"
    return Path(llm_config).stem


def debug_dir_for(run_dir: str | Path) -> Path:
    return Path(run_dir) / "debug_logs"


def trace_path_for(run_dir: str | Path, index: int) -> Path:
    return debug_dir_for(run_dir) / "llm_calls" / f"{index:06d}.jsonl"


def write_single_case_run(
    *,
    run_dir: str | Path,
    run_id: str,
    run_type: str,
    result: SingleCaseResult,
    args: Any,
    started_at: str,
    completed_at: str,
    elapsed_sec: float,
) -> None:
    path = Path(run_dir)
    path.mkdir(parents=True, exist_ok=True)
    trace_rows = read_jsonl(trace_path_for(path, result.index))
    case_metrics = build_case_metrics(
        run_id=run_id,
        run_type=run_type,
        result=result,
        trace_rows=trace_rows,
        elapsed_sec=elapsed_sec,
    )
    scoreboard = build_scoreboard_row(
        case_metrics=case_metrics,
        result=result,
        args=args,
        model_alias=model_alias_from_config(getattr(args, "llm_config", None)),
    )
    _write_csv(path / "SCOREBOARD.csv", SCOREBOARD_FIELDS, [scoreboard])
    _append_jsonl(path / "case_metrics.jsonl", case_metrics)
    _write_json(
        path / "run_meta.json",
        {
            "run_id": run_id,
            "run_type": run_type,
            "started_at": started_at,
            "completed_at": completed_at,
            "hostname": socket.gethostname(),
            "command": sys.argv,
            "args": vars(args),
            "git_commit": _git_commit(Path.cwd()),
            "files": {
                "scoreboard": "SCOREBOARD.csv",
                "case_metrics": "case_metrics.jsonl",
                "debug_logs": "debug_logs/",
            },
        },
    )


def append_case_metrics(run_dir: str | Path, case_metrics: dict[str, Any]) -> None:
    _append_jsonl(Path(run_dir) / "case_metrics.jsonl", case_metrics)


def append_error_case(run_dir: str | Path, payload: dict[str, Any]) -> None:
    _append_jsonl(Path(run_dir) / "error_cases.jsonl", payload)


def append_jsonl(path: str | Path, payload: dict[str, Any]) -> None:
    _append_jsonl(Path(path), payload)


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    _atomic_write_text(Path(path), content)


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    _write_json(Path(path), payload)


def write_scoreboard(run_dir: str | Path, rows: list[dict[str, Any]]) -> None:
    _write_csv(Path(run_dir) / "SCOREBOARD.csv", SCOREBOARD_FIELDS, rows)


def write_run_meta(
    *,
    run_dir: str | Path,
    run_id: str,
    run_type: str,
    args: Any,
    started_at: str,
    completed_at: str | None,
    elapsed_sec: float | None,
    extra: dict[str, Any] | None = None,
) -> None:
    path = Path(run_dir)
    payload = {
        "run_id": run_id,
        "run_type": run_type,
        "started_at": started_at,
        "completed_at": completed_at,
        "elapsed_sec": round(elapsed_sec, 3) if elapsed_sec is not None else None,
        "hostname": socket.gethostname(),
        "command": sys.argv,
        "args": vars(args),
        "git_commit": _git_commit(Path.cwd()),
        "files": {
            "scoreboard": "SCOREBOARD.csv",
            "case_metrics": "case_metrics.jsonl",
            "error_cases": "error_cases.jsonl",
            "checkpoint": "checkpoint.json",
            "pause_events": "pause_events.jsonl",
            "debug_logs": "debug_logs/",
        },
    }
    if extra:
        payload.update(extra)
    _write_json(path / "run_meta.json", payload)


def build_case_metrics(
    *,
    run_id: str,
    run_type: str,
    result: SingleCaseResult,
    trace_rows: list[dict[str, Any]],
    elapsed_sec: float,
) -> dict[str, Any]:
    usage = summarize_trace_rows(trace_rows)
    if usage["llm_calls"] == 0:
        usage = _usage_from_metadata(result.metadata)
    task_score = _task_score(result.correct)
    return {
        "run_id": run_id,
        "run_type": run_type,
        "repo": result.repo,
        "dataset": result.dataset,
        "index": result.index,
        "status": _status(result.correct),
        "error_type": None,
        "error_message": None,
        "actual_agent_nums":result.metadata.get("actual_agent_nums",len(result.metadata.get("agent_names", [])) or None),
        "hotpotqa_em":result.metadata.get("hotpotqa", {}).get("em"),
        "hotpotqa_f1":result.metadata.get("hotpotqa", {}).get("f1"),
        "task_score": task_score,
        "input_tokens": usage["input_tokens"],
        "cached_input_tokens": usage["cached_input_tokens"],
        "cache_write_input_tokens": usage["cache_write_input_tokens"],
        "output_tokens": usage["output_tokens"],
        "reasoning_tokens": usage["reasoning_tokens"],
        "total_tokens": usage["total_tokens"],
        "comm_tokens": _metadata_number(result.metadata, "comm_tokens", "communication_tokens"),
        "response_models": usage["response_models"],
        "api_input_cost_usd": usage["api_input_cost_usd"],
        "api_cached_input_cost_usd": usage["api_cached_input_cost_usd"],
        "api_cache_write_cost_usd": usage["api_cache_write_cost_usd"],
        "api_output_cost_usd": usage["api_output_cost_usd"],
        "api_cost_usd": usage["api_cost_usd"],
        "llm_calls": usage["llm_calls"],
        "failed_llm_calls": usage["failed_llm_calls"],
        "http_attempts": usage["http_attempts"],
        "pricing_missing_calls": usage["pricing_missing_calls"],
        "p50_latency_ms": usage["p50_latency_ms"],
        "p95_latency_ms": usage["p95_latency_ms"],
        "elapsed_sec": round(elapsed_sec, 3),
    }


def build_scoreboard_row(
    *,
    case_metrics: dict[str, Any],
    result: SingleCaseResult,
    args: Any,
    model_alias: str,
) -> dict[str, Any]:
    return {
        "run_id": case_metrics["run_id"],
        "run_type": case_metrics["run_type"],
        "repo": result.repo,
        "dataset": result.dataset,
        "model": model_alias,
        "response_models": case_metrics["response_models"],
        "agent_nums": getattr(args, "agent_nums", None),
        "num_rounds": getattr(args, "num_rounds", None),
        "total_cases": 1,
        "completed_cases": 1 if case_metrics["status"] in {"success", "wrong", "unscored"} else 0,
        "failed_cases": 0 if case_metrics["status"] in {"success", "wrong", "unscored"} else 1,
        "scored_cases": 1 if case_metrics["status"] in {"success", "wrong"} else 0,
        "correct_cases": 1 if case_metrics["status"] == "success" else 0,
        "wrong_cases": 1 if case_metrics["status"] == "wrong" else 0,
        "unscored_cases": 1 if case_metrics["status"] == "unscored" else 0,
        "accuracy": _single_accuracy(case_metrics["status"]),
        "task_score": case_metrics["task_score"],
        "input_tokens": case_metrics["input_tokens"],
        "cached_input_tokens": case_metrics["cached_input_tokens"],
        "cache_write_input_tokens": case_metrics["cache_write_input_tokens"],
        "output_tokens": case_metrics["output_tokens"],
        "reasoning_tokens": case_metrics["reasoning_tokens"],
        "total_tokens": case_metrics["total_tokens"],
        "comm_tokens": case_metrics["comm_tokens"],
        "api_input_cost_usd": case_metrics["api_input_cost_usd"],
        "api_cached_input_cost_usd": case_metrics["api_cached_input_cost_usd"],
        "api_cache_write_cost_usd": case_metrics["api_cache_write_cost_usd"],
        "api_output_cost_usd": case_metrics["api_output_cost_usd"],
        "api_cost_usd": case_metrics["api_cost_usd"],
        "llm_calls": case_metrics["llm_calls"],
        "failed_llm_calls": case_metrics["failed_llm_calls"],
        "http_attempts": case_metrics["http_attempts"],
        "pricing_missing_calls": case_metrics["pricing_missing_calls"],
        "p50_latency_ms": case_metrics["p50_latency_ms"],
        "p95_latency_ms": case_metrics["p95_latency_ms"],
        "elapsed_sec": case_metrics["elapsed_sec"],
    }


def build_error_case_metrics(
    *,
    run_id: str,
    run_type: str,
    repo: str,
    dataset: str,
    index: int,
    elapsed_sec: float,
    error: BaseException | str,
    trace_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if isinstance(error, BaseException):
        error_type = type(error).__name__
        error_message = str(error)
    else:
        error_type = "Error"
        error_message = error
    usage = summarize_trace_rows(trace_rows or [])
    return {
        "run_id": run_id,
        "run_type": run_type,
        "repo": repo,
        "dataset": dataset,
        "index": index,
        "status": "error",
        "error_type": error_type,
        "error_message": _shorten(redact_sensitive_text(error_message)),
        "task_score": None,
        "input_tokens": usage["input_tokens"],
        "cached_input_tokens": usage["cached_input_tokens"],
        "cache_write_input_tokens": usage["cache_write_input_tokens"],
        "output_tokens": usage["output_tokens"],
        "reasoning_tokens": usage["reasoning_tokens"],
        "total_tokens": usage["total_tokens"],
        "comm_tokens": None,
        "response_models": usage["response_models"],
        "api_input_cost_usd": usage["api_input_cost_usd"],
        "api_cached_input_cost_usd": usage["api_cached_input_cost_usd"],
        "api_cache_write_cost_usd": usage["api_cache_write_cost_usd"],
        "api_output_cost_usd": usage["api_output_cost_usd"],
        "api_cost_usd": usage["api_cost_usd"],
        "llm_calls": usage["llm_calls"],
        "failed_llm_calls": usage["failed_llm_calls"],
        "http_attempts": usage["http_attempts"],
        "pricing_missing_calls": usage["pricing_missing_calls"],
        "p50_latency_ms": usage["p50_latency_ms"],
        "p95_latency_ms": usage["p95_latency_ms"],
        "elapsed_sec": round(elapsed_sec, 3),
    }


def build_aggregate_scoreboard_row(
    *,
    run_id: str,
    run_type: str,
    repo: str,
    dataset: str,
    model_alias: str,
    agent_nums: int,
    num_rounds: int,
    total_cases: int,
    case_metrics: list[dict[str, Any]],
    elapsed_sec: float,
) -> dict[str, Any]:
    completed_statuses = {"success", "wrong", "unscored"}
    completed = [row for row in case_metrics if row.get("status") in completed_statuses]
    scored = [row for row in case_metrics if row.get("status") in {"success", "wrong"}]
    scores = [_number(row.get("task_score")) for row in scored]
    scores = [score for score in scores if score is not None]
    p50_values = [_number(row.get("p50_latency_ms")) for row in case_metrics]
    p95_values = [_number(row.get("p95_latency_ms")) for row in case_metrics]
    p50_values = [value for value in p50_values if value is not None]
    p95_values = [value for value in p95_values if value is not None]
    cost_values = [_number(row.get("api_cost_usd")) for row in case_metrics]
    cost_values = [value for value in cost_values if value is not None]
    response_models = sorted(
        {
            model.strip()
            for row in case_metrics
            for model in str(row.get("response_models") or "").split(",")
            if model.strip()
        }
    )
    correct_cases = sum(1 for row in case_metrics if row.get("status") == "success")
    wrong_cases = sum(1 for row in case_metrics if row.get("status") == "wrong")
    return {
        "run_id": run_id,
        "run_type": run_type,
        "repo": repo,
        "dataset": dataset,
        "model": model_alias,
        "response_models": ",".join(response_models) or None,
        "agent_nums": next((x["actual_agent_nums"] for x in case_metrics if x.get("actual_agent_nums")),agent_nums),
        "num_rounds": num_rounds,
        "total_cases": total_cases,
        "completed_cases": len(completed),
        "failed_cases": sum(1 for row in case_metrics if row.get("status") == "error"),
        "scored_cases": len(scored),
        "correct_cases": correct_cases,
        "wrong_cases": wrong_cases,
        "unscored_cases": sum(1 for row in case_metrics if row.get("status") == "unscored"),
        "hotpotqa_em": (sum(float(x.get("hotpotqa_em") or 0) for x in case_metrics)/total_cases if dataset=="hotpotqa" and len(case_metrics)==total_cases and total_cases else None),
        "hotpotqa_f1": (sum(float(x.get("hotpotqa_f1") or 0) for x in case_metrics)/total_cases if dataset=="hotpotqa" and len(case_metrics)==total_cases and total_cases else None),
        "accuracy": (round(correct_cases / total_cases, 6) if total_cases and len(case_metrics)==total_cases
                     and not (dataset=="humaneval_plus" and any(row.get("status")=="unscored" for row in case_metrics)) else None),
        "task_score": (round(sum(scores) / total_cases, 6) if total_cases and len(case_metrics)==total_cases
                       and not (dataset=="humaneval_plus" and any(row.get("status")=="unscored" for row in case_metrics)) else None),
        "input_tokens": _sum_int(row.get("input_tokens") for row in case_metrics),
        "cached_input_tokens": _sum_int(
            row.get("cached_input_tokens") for row in case_metrics
        ),
        "cache_write_input_tokens": _sum_int(
            row.get("cache_write_input_tokens") for row in case_metrics
        ),
        "output_tokens": _sum_int(row.get("output_tokens") for row in case_metrics),
        "reasoning_tokens": _sum_int(row.get("reasoning_tokens") for row in case_metrics),
        "total_tokens": _sum_int(row.get("total_tokens") for row in case_metrics),
        "comm_tokens": _sum_number(row.get("comm_tokens") for row in case_metrics),
        "api_input_cost_usd": _sum_rounded(
            row.get("api_input_cost_usd") for row in case_metrics
        ),
        "api_cached_input_cost_usd": _sum_rounded(
            row.get("api_cached_input_cost_usd") for row in case_metrics
        ),
        "api_cache_write_cost_usd": _sum_rounded(
            row.get("api_cache_write_cost_usd") for row in case_metrics
        ),
        "api_output_cost_usd": _sum_rounded(
            row.get("api_output_cost_usd") for row in case_metrics
        ),
        "api_cost_usd": round(sum(cost_values), 8) if cost_values else None,
        "llm_calls": _sum_int(row.get("llm_calls") for row in case_metrics) or 0,
        "failed_llm_calls": _sum_int(
            row.get("failed_llm_calls") for row in case_metrics
        ) or 0,
        "http_attempts": _sum_int(row.get("http_attempts") for row in case_metrics) or 0,
        "pricing_missing_calls": _sum_int(
            row.get("pricing_missing_calls") for row in case_metrics
        ) or 0,
        "p50_latency_ms": _percentile(p50_values, 50),
        "p95_latency_ms": _percentile(p95_values, 95),
        "elapsed_sec": round(elapsed_sec, 3),
    }


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    jsonl_path = Path(path)
    if not jsonl_path.exists():
        return []
    rows = []
    lines = jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines()
    for line_number, line in enumerate(lines, start=1):
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                # A process can be killed in the middle of the final append. Earlier
                # malformed lines indicate real corruption and must not be hidden.
                if line_number == len(lines):
                    break
                raise ValueError(f"Malformed JSONL at {jsonl_path}:{line_number}")
    return rows


def repair_jsonl_tail(path: str | Path) -> bool:
    """Remove only an incomplete final JSONL record and make the tail append-safe."""
    jsonl_path = Path(path)
    if not jsonl_path.exists():
        return False
    data = jsonl_path.read_bytes()
    if not data:
        return False

    lines = data.splitlines(keepends=True)
    valid_bytes = 0
    for line_number, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if not stripped:
            valid_bytes += len(raw_line)
            continue
        try:
            json.loads(stripped.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            if line_number != len(lines):
                raise ValueError(f"Malformed JSONL at {jsonl_path}:{line_number}")
            with jsonl_path.open("r+b") as handle:
                handle.truncate(valid_bytes)
                handle.flush()
                os.fsync(handle.fileno())
            return True
        valid_bytes += len(raw_line)

    if not data.endswith(b"\n"):
        descriptor = os.open(jsonl_path, os.O_APPEND | os.O_WRONLY)
        try:
            os.write(descriptor, b"\n")
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        return True
    return False


def redact_sensitive_text(value: Any) -> str:
    """Remove common API-key shapes before persisting exception messages."""
    text = str(value)
    text = re.sub(r"(?i)(authorization\s*[:=]\s*bearer\s+)[^\s,;}]+", r"\1[REDACTED]", text)
    text = re.sub(r"\bsk-[A-Za-z0-9_-]{8,}\b", "[REDACTED_OPENAI_KEY]", text)
    return text


def result_payload(result: SingleCaseResult) -> dict[str, Any]:
    return asdict(result)


def summarize_trace_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    successful = [row for row in rows if not row.get("error")]
    latencies = [_number(row.get("latency_ms")) for row in successful]
    latencies = [value for value in latencies if value is not None]
    costs = [_number(row.get("api_cost_usd")) for row in successful]
    costs = [value for value in costs if value is not None]
    response_models = sorted({str(row.get("model")) for row in successful if row.get("model")})
    return {
        "input_tokens": _sum_int(row.get("prompt_tokens") for row in successful),
        "cached_input_tokens": _sum_int(
            row.get("cached_input_tokens") for row in successful
        ),
        "cache_write_input_tokens": _sum_int(
            row.get("cache_write_input_tokens") for row in successful
        ),
        "output_tokens": _sum_int(row.get("completion_tokens") for row in successful),
        "reasoning_tokens": _sum_int(row.get("reasoning_tokens") for row in successful),
        "total_tokens": _sum_trace_total_tokens(successful),
        "response_models": ",".join(response_models) or None,
        "api_input_cost_usd": _sum_rounded(
            row.get("api_input_cost_usd") for row in successful
        ),
        "api_cached_input_cost_usd": _sum_rounded(
            row.get("api_cached_input_cost_usd") for row in successful
        ),
        "api_cache_write_cost_usd": _sum_rounded(
            row.get("api_cache_write_cost_usd") for row in successful
        ),
        "api_output_cost_usd": _sum_rounded(
            row.get("api_output_cost_usd") for row in successful
        ),
        "api_cost_usd": round(sum(costs), 8) if costs else None,
        "llm_calls": len(successful),
        "failed_llm_calls": len(rows) - len(successful),
        "http_attempts": sum(_trace_http_attempts(row) for row in rows),
        "pricing_missing_calls": sum(
            1
            for row in successful
            if row.get("api_cost_usd") is None
            and row.get("pricing_status") not in {"local_no_charge"}
        ),
        "p50_latency_ms": _percentile(latencies, 50),
        "p95_latency_ms": _percentile(latencies, 95),
    }


def _usage_from_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    input_tokens = _metadata_number(metadata, "input_tokens", "prompt_tokens")
    output_tokens = _metadata_number(metadata, "output_tokens", "completion_tokens")
    return {
        "input_tokens": input_tokens,
        "cached_input_tokens": _metadata_number(metadata, "cached_input_tokens"),
        "cache_write_input_tokens": _metadata_number(metadata, "cache_write_input_tokens"),
        "output_tokens": output_tokens,
        "reasoning_tokens": _metadata_number(metadata, "reasoning_tokens"),
        "total_tokens": _metadata_number(metadata, "total_tokens"),
        "response_models": metadata.get("response_models"),
        "api_input_cost_usd": _metadata_number(metadata, "api_input_cost_usd"),
        "api_cached_input_cost_usd": _metadata_number(
            metadata, "api_cached_input_cost_usd"
        ),
        "api_cache_write_cost_usd": _metadata_number(
            metadata, "api_cache_write_cost_usd"
        ),
        "api_output_cost_usd": _metadata_number(metadata, "api_output_cost_usd"),
        "api_cost_usd": _metadata_number(metadata, "api_cost_usd"),
        "llm_calls": _metadata_number(metadata, "llm_calls", "response_count") or 0,
        "failed_llm_calls": _metadata_number(metadata, "failed_llm_calls") or 0,
        "http_attempts": _metadata_number(metadata, "http_attempts") or 0,
        "pricing_missing_calls": _metadata_number(metadata, "pricing_missing_calls") or 0,
        "p50_latency_ms": _metadata_number(metadata, "p50_latency_ms"),
        "p95_latency_ms": _metadata_number(metadata, "p95_latency_ms"),
    }


def _metadata_number(metadata: dict[str, Any], *keys: str) -> int | float | None:
    for key in keys:
        value = metadata.get(key)
        if isinstance(value, list):
            numbers = [_number(item) for item in value]
            numbers = [item for item in numbers if item is not None]
            return sum(numbers) if numbers else None
        number = _number(value)
        if number is not None:
            return number
    return None


def _sum_int(values: Any) -> int | None:
    total = 0
    found = False
    for value in values:
        number = _number(value)
        if number is not None:
            total += int(number)
            found = True
    return total if found else None


def _sum_number(values: Any) -> int | float | None:
    total = 0.0
    found = False
    integer = True
    for value in values:
        number = _number(value)
        if number is not None:
            total += float(number)
            integer = integer and float(number).is_integer()
            found = True
    if not found:
        return None
    return int(total) if integer else round(total, 6)


def _sum_rounded(values: Any, digits: int = 10) -> float | None:
    numbers = [_number(value) for value in values]
    present = [float(value) for value in numbers if value is not None]
    return round(sum(present), digits) if present else None


def _sum_trace_total_tokens(rows: list[dict[str, Any]]) -> int | None:
    totals: list[int] = []
    for row in rows:
        total = _number(row.get("total_tokens"))
        if total is None:
            prompt = _number(row.get("prompt_tokens"))
            completion = _number(row.get("completion_tokens"))
            if prompt is not None or completion is not None:
                total = (prompt or 0) + (completion or 0)
        if total is not None:
            totals.append(int(total))
    return sum(totals) if totals else None


def _trace_http_attempts(row: dict[str, Any]) -> int:
    attempts = _number(row.get("http_attempts"))
    if attempts is not None:
        return max(int(attempts), 0)
    # Legacy trace rows represented one logical call but had no attempts field.
    return 1


def _number(value: Any) -> int | float | None:
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    if number.is_integer():
        return int(number)
    return number


def _percentile(values: list[int | float], percentile: int) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return round(ordered[0], 3)
    rank = (len(ordered) - 1) * (percentile / 100)
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return round(ordered[int(rank)], 3)
    weight = rank - lower
    return round(ordered[lower] * (1 - weight) + ordered[upper] * weight, 3)


def _task_score(correct: bool | None) -> float | None:
    if correct is True:
        return 1.0
    if correct is False:
        return 0.0
    return None


def _status(correct: bool | None) -> str:
    if correct is True:
        return "success"
    if correct is False:
        return "wrong"
    return "unscored"


def _single_accuracy(status: str) -> float | None:
    if status == "success":
        return 1.0
    if status == "wrong":
        return 0.0
    return None


def _shorten(text: str, limit: int = 1000) -> str:
    text = " ".join(str(text).split())
    if len(text) <= limit:
        return text
    return f"{text[:limit]}..."


def _write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    for row in rows:
        writer.writerow({field: _csv_value(row.get(field)) for field in fields})
    _atomic_write_text(path, buffer.getvalue())


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
    descriptor = os.open(path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o644)
    try:
        offset = 0
        while offset < len(encoded):
            offset += os.write(descriptor, encoded[offset:])
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    _atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        try:
            directory_fd = os.open(path.parent, os.O_RDONLY)
        except OSError:
            return
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        temporary.unlink(missing_ok=True)


def _csv_value(value: Any) -> Any:
    return "" if value is None else value


def _slug(value: str) -> str:
    return "".join(ch if ch.isalnum() else "-" for ch in str(value).lower()).strip("-") or "none"


def _git_commit(cwd: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    except OSError:
        return None
    commit = result.stdout.strip()
    return commit or None
