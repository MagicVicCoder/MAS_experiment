#!/usr/bin/env python3
"""Run shared eval cases across repositories and datasets."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable

from shared_utils.eval.adapters import get_adapter
from shared_utils.eval.adapters.base import SingleCaseResult, resolve_graph_mode
from shared_utils.eval.datasets import SUPPORTED_DATASETS, canonical_dataset_name, load_eval_records
from shared_utils.eval.resume import (
    COMPLETED_CASE_STATUSES,
    QuotaExhaustedPause,
    is_quota_exhaustion_error,
    latest_case_metrics,
    plan_case_metrics,
    should_skip_recorded_case,
)
from shared_utils.eval.run_logging import (
    append_case_metrics,
    append_error_case,
    append_jsonl,
    build_aggregate_scoreboard_row,
    build_case_metrics,
    build_error_case_metrics,
    debug_dir_for,
    make_run_id,
    model_alias_from_config,
    read_jsonl,
    redact_sensitive_text,
    repair_jsonl_tail,
    run_dir_for,
    summarize_trace_rows,
    trace_path_for,
    write_json,
    write_jsonl,
    write_run_meta,
    write_scoreboard,
)


EXPERIMENTS_ROOT = Path(__file__).resolve().parents[3]
REPO_DIRS = {
    "agp": "AGP",
    "agentprune": "AgentPrune",
    "dala": "Cost-Effective-Communication",
    "dylan": "DyLAN",
    "gdesigner": "GDesigner",
    "moc": "MOC",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run one-round shared evaluation across repositories and datasets. "
            "By default this schedules every supported repository and dataset."
        )
    )
    parser.add_argument(
        "--repos",
        nargs="+",
        default=sorted(REPO_DIRS),
        choices=sorted(REPO_DIRS),
        help="Repositories to run. Defaults to all supported repositories.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=list(SUPPORTED_DATASETS),
        help=(
            "Datasets to run. Defaults to all canonical datasets: "
            f"{', '.join(SUPPORTED_DATASETS)}. Aliases are accepted."
        ),
    )
    parser.add_argument("--data-root", default=None)
    parser.add_argument(
        "--llm-config",
        required=True,
        help="Explicit shared LLM config. Use mock_llm.json for resource-light tests.",
    )
    parser.add_argument("--agent-nums", type=int, default=1)
    parser.add_argument("--num-rounds", type=int, default=1)
    parser.add_argument(
        "--mode",
        choices=["auto", "DirectAnswer", "FullConnected", "MethodDefault"],
        default="auto",
        help="auto selects DirectAnswer for one agent and FullConnected for multiple agents.",
    )
    parser.add_argument("--max-time", type=int, default=120)
    parser.add_argument(
        "--gpu-policy",
        choices=["auto", "force-auto", "cpu", "none"],
        default="auto",
        help="Repo subprocess GPU policy.",
    )
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum cases per repo/dataset after --start-index. Omit to run all records.",
    )
    parser.add_argument(
        "--sample-percent",
        type=float,
        default=None,
        help=(
            "Percentage of each dataset to run per repo after --start-index. "
            "Uses ceil and keeps at least one case for non-empty selections. "
            "Mutually exclusive with --limit."
        ),
    )
    parser.add_argument("--run-type", choices=["smoke", "eval"], default="eval")
    parser.add_argument("--run-id", default=None, help="Suite run id. Defaults to a timestamped id.")
    parser.add_argument(
        "--resume",
        default=None,
        help=(
            "Resume an existing suite directory. The saved plan and critical arguments must "
            "match; completed cases are skipped."
        ),
    )
    parser.add_argument(
        "--retry-errors",
        action="store_true",
        help="When resuming, retry cases whose latest durable status is error.",
    )
    parser.add_argument("--output-root", default="outputs")
    parser.add_argument(
        "--output-jsonl",
        default=None,
        help="Optional JSONL file receiving compact success/error payloads for every attempted case.",
    )
    parser.add_argument(
        "--progress",
        choices=["auto", "plain", "tqdm", "none"],
        default="auto",
        help="Progress display. auto uses tqdm when installed, otherwise a plain terminal bar.",
    )
    parser.add_argument(
        "--strict-datasets",
        action="store_true",
        help="Fail if a selected dataset is missing or unreadable instead of recording it as skipped.",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop on the first case failure. By default failures are logged and the run continues.",
    )
    parser.add_argument(
        "--skip-preflight",
        action="store_true",
        help="Skip the default one-case preflight for every planned repo/dataset combination.",
    )
    parser.add_argument(
        "--max-preflight-failures",
        type=int,
        default=0,
        help=(
            "Continue the full suite when no more than this many preflight combinations fail. "
            "Defaults to 0 (fail closed). Failed preflight combinations remain in the main plan."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Resolve repositories, datasets and case counts, then exit without running adapters.",
    )
    return parser.parse_args()


async def main_async() -> int:
    args = parse_args()
    _validate_selection_args(args)
    if args.resume and args.dry_run:
        raise ValueError("--resume and --dry-run cannot be combined")
    args.mode = resolve_graph_mode(args.mode, args.agent_nums)
    repos = [repo.lower() for repo in args.repos]
    datasets = [canonical_dataset_name(dataset) for dataset in args.datasets]
    model_alias = model_alias_from_config(args.llm_config)
    resumed = bool(args.resume)
    previous_elapsed = 0.0
    resume_count = 0

    if resumed:
        suite_dir = _resolve_resume_dir(args.resume, args.output_root, args.run_type)
        saved_meta = _read_json(suite_dir / "run_meta.json")
        suite_id = str(saved_meta.get("run_id") or "")
        if not suite_id:
            raise ValueError(f"Resume metadata has no run_id: {suite_dir / 'run_meta.json'}")
        _validate_resume_args(args, saved_meta)
        saved_args = saved_meta.get("args") or {}
        if isinstance(saved_args, dict) and saved_args.get("skip_preflight"):
            args.skip_preflight = True
        started_at = str(saved_meta.get("started_at") or _utc_now())
        previous_elapsed = float(saved_meta.get("elapsed_sec") or 0.0)
        resume_count = int(saved_meta.get("resume_count") or 0) + 1
    else:
        suite_id = args.run_id or make_run_id(
            run_type=args.run_type,
            repo="all",
            dataset="all",
            model_alias=model_alias,
            agent_nums=args.agent_nums,
            num_rounds=args.num_rounds,
        )
        suite_dir = run_dir_for(args.output_root, args.run_type, suite_id)
        if (suite_dir / "run_meta.json").exists():
            raise FileExistsError(f"Run already exists; use --resume {suite_dir}")
        started_at = _utc_now()

    suite_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    plans, skipped = _build_plans(args, repos, datasets, suite_id)
    plan_payload = {
        "suite_id": suite_id,
        "repos": repos,
        "datasets": datasets,
        "total_cases": sum(plan.total_cases for plan in plans),
        "planned_runs": [plan.asdict() for plan in plans],
        "skipped_runs": skipped,
    }
    if resumed:
        _validate_saved_plan(plan_payload, _read_json(suite_dir / "plan.json"))
        _repair_resume_jsonl_files(suite_dir)
        _rebuild_suite_case_metrics(plans, suite_dir)
    else:
        for item in skipped:
            append_jsonl(suite_dir / "skipped_runs.jsonl", item)
        write_json(suite_dir / "plan.json", plan_payload)

    total_cases = sum(plan.total_cases for plan in plans)
    elapsed_now = previous_elapsed
    counts = _suite_counts(plans, suite_dir)
    write_run_meta(
        run_dir=suite_dir,
        run_id=suite_id,
        run_type=args.run_type,
        args=args,
        started_at=started_at,
        completed_at=None,
        elapsed_sec=elapsed_now,
        extra={
            "status": "running",
            "suite": True,
            "resumed": resumed,
            "resume_count": resume_count,
            "resumed_at": _utc_now() if resumed else None,
            "resume_signature": _resume_signature(args),
            "total_cases": total_cases,
            **counts,
        },
    )
    _write_suite_checkpoint(
        suite_dir=suite_dir,
        suite_id=suite_id,
        status="running",
        total_cases=total_cases,
        counts=counts,
        resume_count=resume_count,
    )

    if args.dry_run:
        _print_plan(plans, skipped, suite_dir)
        write_run_meta(
            run_dir=suite_dir,
            run_id=suite_id,
            run_type=args.run_type,
            args=args,
            started_at=started_at,
            completed_at=_utc_now(),
            elapsed_sec=time.perf_counter() - started,
            extra={
                "status": "dry_run",
                "suite": True,
                "resume_signature": _resume_signature(args),
            },
        )
        return 0

    if not args.skip_preflight and not (resumed and _preflight_passed(suite_dir)):
        preflight_results = await _run_preflight(plans=plans, args=args, suite_dir=suite_dir)
        quota_pause = next(
            (item for item in preflight_results if item["status"] == "paused_quota"),
            None,
        )
        if quota_pause:
            elapsed_sec = previous_elapsed + (time.perf_counter() - started)
            counts = _suite_counts(plans, suite_dir)
            _write_suite_checkpoint(
                suite_dir=suite_dir,
                suite_id=suite_id,
                status="paused_quota",
                total_cases=total_cases,
                counts=counts,
                resume_count=resume_count,
                last_event=quota_pause,
            )
            write_run_meta(
                run_dir=suite_dir,
                run_id=suite_id,
                run_type=args.run_type,
                args=args,
                started_at=started_at,
                completed_at=None,
                elapsed_sec=elapsed_sec,
                extra={
                    "status": "paused_quota",
                    "suite": True,
                    "paused_at": _utc_now(),
                    "pause_phase": "preflight",
                    "resume_count": resume_count,
                    "resume_signature": _resume_signature(args),
                    "total_cases": total_cases,
                    **counts,
                },
            )
            _print_resume_hint(suite_dir, quota_pause)
            return 75
        preflight_failures = [item for item in preflight_results if item["status"] == "failed"]
        if len(preflight_failures) > args.max_preflight_failures:
            elapsed_sec = previous_elapsed + (time.perf_counter() - started)
            write_run_meta(
                run_dir=suite_dir,
                run_id=suite_id,
                run_type=args.run_type,
                args=args,
                started_at=started_at,
                completed_at=_utc_now(),
                elapsed_sec=elapsed_sec,
                extra={
                    "status": "preflight_failed",
                    "suite": True,
                    "preflight_runs": len(preflight_results),
                    "preflight_failures": len(preflight_failures),
                    "resume_count": resume_count,
                    "resume_signature": _resume_signature(args),
                },
            )
            print(f"Preflight failed for {len(preflight_failures)}/{len(preflight_results)} planned runs.")
            print(f"Saved preflight outputs to: {suite_dir / 'preflight'}")
            return 2
        if preflight_failures:
            print(
                f"Preflight failed for {len(preflight_failures)}/{len(preflight_results)} planned runs, "
                f"within the allowed threshold of {args.max_preflight_failures}; continuing the full suite.",
                flush=True,
            )

    remaining_cases = sum(_remaining_case_count(plan, suite_dir, args.retry_errors) for plan in plans)
    progress = Progress(remaining_cases, mode=args.progress)
    exit_code = 0

    try:
        for plan in plans:
            await _run_plan(
                plan=plan,
                args=args,
                model_alias=model_alias,
                progress=progress,
                suite_dir=suite_dir,
            )
            _rebuild_suite_case_metrics(plans, suite_dir)
            suite_rows = _build_suite_rows(plans, args, model_alias, suite_dir)
            write_scoreboard(suite_dir, suite_rows)
    except QuotaExhaustedPause as exc:
        _rebuild_suite_case_metrics(plans, suite_dir)
        suite_rows = _build_suite_rows(plans, args, model_alias, suite_dir)
        write_scoreboard(suite_dir, suite_rows)
        counts = _suite_counts(plans, suite_dir)
        elapsed_sec = previous_elapsed + (time.perf_counter() - started)
        pause_event = _latest_pause_event(suite_dir)
        _write_suite_checkpoint(
            suite_dir=suite_dir,
            suite_id=suite_id,
            status="paused_quota",
            total_cases=total_cases,
            counts=counts,
            resume_count=resume_count,
            last_event=pause_event,
        )
        write_run_meta(
            run_dir=suite_dir,
            run_id=suite_id,
            run_type=args.run_type,
            args=args,
            started_at=started_at,
            completed_at=None,
            elapsed_sec=elapsed_sec,
            extra={
                "status": "paused_quota",
                "suite": True,
                "paused_at": _utc_now(),
                "pause_phase": "suite",
                "resume_count": resume_count,
                "resume_signature": _resume_signature(args),
                "total_cases": total_cases,
                **counts,
            },
        )
        _print_resume_hint(suite_dir, pause_event or {"error_message": str(exc)})
        return 75
    except BaseException as exc:
        _rebuild_suite_case_metrics(plans, suite_dir)
        suite_rows = _build_suite_rows(plans, args, model_alias, suite_dir)
        write_scoreboard(suite_dir, suite_rows)
        counts = _suite_counts(plans, suite_dir)
        elapsed_sec = previous_elapsed + (time.perf_counter() - started)
        status = "interrupted" if isinstance(exc, (KeyboardInterrupt, asyncio.CancelledError)) else "failed"
        _write_suite_checkpoint(
            suite_dir=suite_dir,
            suite_id=suite_id,
            status=status,
            total_cases=total_cases,
            counts=counts,
            resume_count=resume_count,
            last_event={"error_type": type(exc).__name__, "error_message": redact_sensitive_text(exc)},
        )
        write_run_meta(
            run_dir=suite_dir,
            run_id=suite_id,
            run_type=args.run_type,
            args=args,
            started_at=started_at,
            completed_at=None,
            elapsed_sec=elapsed_sec,
            extra={
                "status": status,
                "suite": True,
                "stopped_at": _utc_now(),
                "stop_error_type": type(exc).__name__,
                "stop_error_message": redact_sensitive_text(exc),
                "resume_count": resume_count,
                "resume_signature": _resume_signature(args),
                "total_cases": total_cases,
                **counts,
            },
        )
        raise
    finally:
        progress.close()

    _rebuild_suite_case_metrics(plans, suite_dir)
    suite_rows = _build_suite_rows(plans, args, model_alias, suite_dir)
    if any(row.get("failed_cases", 0) for row in suite_rows):
        exit_code = 1

    completed_at = _utc_now()
    elapsed_sec = previous_elapsed + (time.perf_counter() - started)
    write_scoreboard(suite_dir, suite_rows)
    counts = _suite_counts(plans, suite_dir)
    final_status = "completed_with_errors" if exit_code else "completed"
    _write_suite_checkpoint(
        suite_dir=suite_dir,
        suite_id=suite_id,
        status=final_status,
        total_cases=total_cases,
        counts=counts,
        resume_count=resume_count,
    )
    write_run_meta(
        run_dir=suite_dir,
        run_id=suite_id,
        run_type=args.run_type,
        args=args,
        started_at=started_at,
        completed_at=completed_at,
        elapsed_sec=elapsed_sec,
        extra={
            "status": final_status,
            "suite": True,
            "total_cases": total_cases,
            **counts,
            "skipped_runs": len(skipped),
            "resume_count": resume_count,
            "resume_signature": _resume_signature(args),
        },
    )
    print(f"Saved suite outputs to: {suite_dir}")
    return exit_code


async def _run_preflight(
    *,
    plans: list["RunPlan"],
    args: argparse.Namespace,
    suite_dir: Path,
) -> list[dict[str, Any]]:
    """Run one representative case for every planned repo/dataset before the suite."""
    preflight_root = suite_dir / "preflight"
    results_path = preflight_root / "preflight_results.jsonl"
    results: list[dict[str, Any]] = []

    for plan in plans:
        record = plan.records[0]
        combo_dir = preflight_root / plan.repo / plan.dataset
        debug_dir = debug_dir_for(combo_dir)
        adapter = get_adapter(plan.repo, repo_root=plan.repo_root)
        started = time.perf_counter()
        try:
            result = await adapter.run_single_case(
                record,
                llm_config=args.llm_config,
                agent_nums=args.agent_nums,
                num_rounds=args.num_rounds,
                mode=args.mode,
                max_time=args.max_time,
                gpu_policy=args.gpu_policy,
                debug_dir=debug_dir,
            )
            usage_snapshot = summarize_trace_rows(
                read_jsonl(trace_path_for(combo_dir, record.index))
            )
            item = {
                "repo": plan.repo,
                "dataset": plan.dataset,
                "index": record.index,
                "status": "passed",
                "prediction": result.prediction,
                "correct": result.correct,
                "elapsed_sec": round(time.perf_counter() - started, 3),
                "usage_snapshot": usage_snapshot,
            }
            metric_error = _required_preflight_metric_error(usage_snapshot)
            if metric_error:
                item.update(
                    {
                        "status": "failed",
                        "error_type": "MissingLLMMetrics",
                        "error_message": metric_error,
                    }
                )
        except Exception as exc:
            quota_exhausted = is_quota_exhaustion_error(exc)
            usage_snapshot = summarize_trace_rows(
                read_jsonl(trace_path_for(combo_dir, record.index))
            )
            item = {
                "repo": plan.repo,
                "dataset": plan.dataset,
                "index": record.index,
                "status": "paused_quota" if quota_exhausted else "failed",
                "error_type": type(exc).__name__,
                "error_message": redact_sensitive_text(exc),
                "elapsed_sec": round(time.perf_counter() - started, 3),
                "usage_snapshot": usage_snapshot,
            }
        results.append(item)
        append_jsonl(results_path, item)
        print(f"[preflight] {plan.repo}/{plan.dataset}[{record.index}] {item['status']}", flush=True)
        if item["status"] == "paused_quota":
            append_jsonl(suite_dir / "pause_events.jsonl", {"phase": "preflight", **item})
            break

    failures = sum(item["status"] == "failed" for item in results)
    quota_pauses = sum(item["status"] == "paused_quota" for item in results)
    summary_status = _preflight_summary_status(
        failures=failures,
        quota_pauses=quota_pauses,
        max_failures=args.max_preflight_failures,
    )
    write_json(
        preflight_root / "summary.json",
        {
            "status": summary_status,
            "total_runs": len(results),
            "passed_runs": len(results) - failures - quota_pauses,
            "failed_runs": failures,
            "paused_quota_runs": quota_pauses,
            "max_failures_allowed": args.max_preflight_failures,
            "results": results,
        },
    )
    return results


def _preflight_summary_status(*, failures: int, quota_pauses: int, max_failures: int) -> str:
    if quota_pauses:
        return "paused_quota"
    if not failures:
        return "passed"
    return "passed_with_failures" if failures <= max_failures else "failed"


def _required_preflight_metric_error(usage: dict[str, Any]) -> str | None:
    if not usage.get("llm_calls"):
        return "Preflight completed without a successful LLM trace row"
    missing = [
        field
        for field in ("input_tokens", "output_tokens", "total_tokens")
        if usage.get(field) is None
    ]
    if missing:
        return f"Preflight LLM trace is missing required usage fields: {', '.join(missing)}"
    if usage.get("pricing_missing_calls"):
        return (
            "Preflight response model has no matching pricing rule; update the LLM config "
            "before starting the paid batch"
        )
    return None


async def _run_plan(
    *,
    plan: "RunPlan",
    args: argparse.Namespace,
    model_alias: str,
    progress: "Progress",
    suite_dir: Path,
) -> dict[str, Any]:
    combo_run_dir = suite_dir / plan.repo / plan.dataset
    combo_run_dir.mkdir(parents=True, exist_ok=True)
    saved_meta = _read_json(combo_run_dir / "run_meta.json", required=False)
    combo_started_at = str(saved_meta.get("started_at") or _utc_now())
    previous_elapsed = float(saved_meta.get("elapsed_sec") or 0.0)
    combo_started = time.perf_counter()
    debug_dir = debug_dir_for(combo_run_dir)
    adapter = get_adapter(plan.repo, repo_root=plan.repo_root)
    persisted = latest_case_metrics(read_jsonl(combo_run_dir / "case_metrics.jsonl"))
    row = _persist_combo_state(
        plan=plan,
        args=args,
        model_alias=model_alias,
        combo_run_dir=combo_run_dir,
        metrics_by_key=persisted,
        started_at=combo_started_at,
        elapsed_sec=previous_elapsed,
        status="running",
    )

    for record in plan.records:
        key = (plan.repo, plan.dataset, int(record.index))
        if should_skip_recorded_case(persisted.get(key), retry_errors=args.retry_errors):
            continue
        label = f"{plan.repo}/{plan.dataset}[{record.index}]"
        case_started = time.perf_counter()
        try:
            result = await adapter.run_single_case(
                record,
                llm_config=args.llm_config,
                agent_nums=args.agent_nums,
                num_rounds=args.num_rounds,
                mode=args.mode,
                max_time=args.max_time,
                gpu_policy=args.gpu_policy,
                debug_dir=debug_dir,
            )
            elapsed_sec = time.perf_counter() - case_started
            metrics = build_case_metrics(
                run_id=plan.run_id,
                run_type=args.run_type,
                result=result,
                trace_rows=read_jsonl(trace_path_for(combo_run_dir, result.index)),
                elapsed_sec=elapsed_sec,
            )
            _write_case_success(
                suite_dir=suite_dir,
                combo_run_dir=combo_run_dir,
                metrics=metrics,
                result=result,
                output_jsonl=args.output_jsonl,
            )
            progress.update(label=label, status=metrics["status"])
        except Exception as exc:
            elapsed_sec = time.perf_counter() - case_started
            trace_rows = read_jsonl(trace_path_for(combo_run_dir, record.index))
            if is_quota_exhaustion_error(exc):
                pause_event = {
                    "timestamp": _utc_now(),
                    "phase": "case",
                    "run_id": plan.run_id,
                    "repo": plan.repo,
                    "dataset": plan.dataset,
                    "index": record.index,
                    "status": "paused_quota",
                    "error_type": type(exc).__name__,
                    "error_message": redact_sensitive_text(exc),
                    "elapsed_sec": round(elapsed_sec, 3),
                    "trace_path": str(trace_path_for(combo_run_dir, record.index)),
                    "usage_snapshot": summarize_trace_rows(trace_rows),
                }
                append_jsonl(combo_run_dir / "pause_events.jsonl", pause_event)
                append_jsonl(suite_dir / "pause_events.jsonl", pause_event)
                combo_elapsed = previous_elapsed + (time.perf_counter() - combo_started)
                row = _persist_combo_state(
                    plan=plan,
                    args=args,
                    model_alias=model_alias,
                    combo_run_dir=combo_run_dir,
                    metrics_by_key=persisted,
                    started_at=combo_started_at,
                    elapsed_sec=combo_elapsed,
                    status="paused_quota",
                    last_event=pause_event,
                )
                raise QuotaExhaustedPause(
                    f"OpenAI quota or credits exhausted at {label}",
                    row=row,
                ) from exc
            metrics = build_error_case_metrics(
                run_id=plan.run_id,
                run_type=args.run_type,
                repo=plan.repo,
                dataset=plan.dataset,
                index=record.index,
                elapsed_sec=elapsed_sec,
                error=exc,
                trace_rows=trace_rows,
            )
            _write_case_error(
                suite_dir=suite_dir,
                combo_run_dir=combo_run_dir,
                debug_dir=debug_dir,
                metrics=metrics,
                record_payload=asdict(record),
                output_jsonl=args.output_jsonl,
            )
            progress.update(label=label, status="error")
        persisted[key] = metrics
        combo_elapsed = previous_elapsed + (time.perf_counter() - combo_started)
        row = _persist_combo_state(
            plan=plan,
            args=args,
            model_alias=model_alias,
            combo_run_dir=combo_run_dir,
            metrics_by_key=persisted,
            started_at=combo_started_at,
            elapsed_sec=combo_elapsed,
            status="running",
            last_event={
                "repo": plan.repo,
                "dataset": plan.dataset,
                "index": record.index,
                "status": metrics["status"],
            },
        )
        if args.fail_fast and metrics["status"] == "error":
            raise RuntimeError(f"--fail-fast stopped after {label}: {metrics['error_message']}")

    combo_elapsed = previous_elapsed + (time.perf_counter() - combo_started)
    final_metrics = _metrics_for_plan(plan, persisted)
    final_status = "completed_with_errors" if any(
        metric.get("status") == "error" for metric in final_metrics
    ) else "completed"
    row = _persist_combo_state(
        plan=plan,
        args=args,
        model_alias=model_alias,
        combo_run_dir=combo_run_dir,
        metrics_by_key=persisted,
        started_at=combo_started_at,
        elapsed_sec=combo_elapsed,
        status=final_status,
        completed_at=_utc_now(),
    )
    return row


def _write_case_success(
    *,
    suite_dir: Path,
    combo_run_dir: Path,
    metrics: dict[str, Any],
    result: SingleCaseResult,
    output_jsonl: str | None,
) -> None:
    compact = {
        "status": metrics["status"],
        "repo": result.repo,
        "dataset": result.dataset,
        "index": result.index,
        "target": result.target,
        "prediction": result.prediction,
        "correct": result.correct,
        "raw_answer": result.raw_answer,
        "metrics": metrics,
    }
    # The per-case JSON is the durable result artifact. The terminal metric is
    # appended only after it exists, so resume never skips a case whose result
    # was not saved.
    write_json(combo_run_dir / "cases" / f"{result.index:06d}.json", compact)
    append_jsonl(combo_run_dir / "case_results.jsonl", compact)
    append_case_metrics(combo_run_dir, metrics)
    append_case_metrics(suite_dir, metrics)
    if output_jsonl:
        append_jsonl(output_jsonl, compact)


def _write_case_error(
    *,
    suite_dir: Path,
    combo_run_dir: Path,
    debug_dir: Path,
    metrics: dict[str, Any],
    record_payload: dict[str, Any],
    output_jsonl: str | None,
) -> None:
    error_payload = {"metrics": metrics, "record": record_payload}
    error_path = debug_dir / "errors" / f"{metrics['index']:06d}.json"
    write_json(error_path, error_payload)
    append_error_case(combo_run_dir, error_payload)
    append_error_case(suite_dir, error_payload)
    append_case_metrics(combo_run_dir, metrics)
    append_case_metrics(suite_dir, metrics)
    if output_jsonl:
        append_jsonl(output_jsonl, {"status": "error", **error_payload})


def _build_plans(
    args: argparse.Namespace,
    repos: list[str],
    datasets: list[str],
    suite_id: str,
) -> tuple[list["RunPlan"], list[dict[str, Any]]]:
    plans = []
    skipped = []
    for repo in repos:
        repo_root = EXPERIMENTS_ROOT / REPO_DIRS[repo]
        for dataset in datasets:
            run_id = f"{suite_id}_{repo}_{dataset}"
            try:
                all_records = load_eval_records(dataset, repo_root=repo_root, data_root=args.data_root)
            except Exception as exc:
                item = {
                    "run_id": run_id,
                    "repo": repo,
                    "dataset": dataset,
                    "status": "skipped",
                    "reason": f"{type(exc).__name__}: {exc}",
                }
                if args.strict_datasets:
                    raise RuntimeError(f"Dataset {dataset!r} for repo {repo!r} is unavailable: {exc}") from exc
                skipped.append(item)
                continue
            if args.start_index < 0:
                raise ValueError("--start-index must be non-negative")
            records = all_records[args.start_index :]
            if args.sample_percent is not None:
                selected_count = math.ceil(len(records) * args.sample_percent / 100)
                if records:
                    selected_count = max(1, min(len(records), selected_count))
                records = records[:selected_count]
            elif args.limit is not None:
                if args.limit < 0:
                    raise ValueError("--limit must be non-negative")
                records = records[: args.limit]
            if not records:
                skipped.append(
                    {
                        "run_id": run_id,
                        "repo": repo,
                        "dataset": dataset,
                        "status": "skipped",
                        "reason": "no records selected",
                        "available_records": len(all_records),
                    }
                )
                continue
            plans.append(
                RunPlan(
                    suite_id=suite_id,
                    run_id=run_id,
                    repo=repo,
                    dataset=dataset,
                    repo_root=repo_root,
                    available_records=len(all_records),
                    total_cases=len(records),
                    records=records,
                    sample_percent=args.sample_percent,
                )
            )
    return plans, skipped


def _persist_combo_state(
    *,
    plan: "RunPlan",
    args: argparse.Namespace,
    model_alias: str,
    combo_run_dir: Path,
    metrics_by_key: dict[tuple[str, str, int], dict[str, Any]],
    started_at: str,
    elapsed_sec: float,
    status: str,
    completed_at: str | None = None,
    last_event: dict[str, Any] | None = None,
) -> dict[str, Any]:
    metrics = _metrics_for_plan(plan, metrics_by_key)
    row = build_aggregate_scoreboard_row(
        run_id=plan.run_id,
        run_type=args.run_type,
        repo=plan.repo,
        dataset=plan.dataset,
        model_alias=model_alias,
        agent_nums=args.agent_nums,
        num_rounds=args.num_rounds,
        total_cases=plan.total_cases,
        case_metrics=metrics,
        elapsed_sec=elapsed_sec,
    )
    write_scoreboard(combo_run_dir, [row])

    next_pending = next(
        (
            record.index
            for record in plan.records
            if not should_skip_recorded_case(
                metrics_by_key.get((plan.repo, plan.dataset, int(record.index))),
                retry_errors=args.retry_errors,
            )
        ),
        None,
    )
    remaining_cases = sum(
        not should_skip_recorded_case(
            metrics_by_key.get((plan.repo, plan.dataset, int(record.index))),
            retry_errors=args.retry_errors,
        )
        for record in plan.records
    )
    checkpoint = {
        "version": 1,
        "suite_id": plan.suite_id,
        "run_id": plan.run_id,
        "repo": plan.repo,
        "dataset": plan.dataset,
        "status": status,
        "updated_at": _utc_now(),
        "planned_cases": plan.total_cases,
        "saved_cases": len(metrics),
        "completed_cases": sum(metric.get("status") in COMPLETED_CASE_STATUSES for metric in metrics),
        "failed_cases": sum(metric.get("status") == "error" for metric in metrics),
        "remaining_cases": remaining_cases,
        "next_pending_index": next_pending,
        "last_event": last_event,
    }
    write_json(combo_run_dir / "checkpoint.json", checkpoint)
    write_run_meta(
        run_dir=combo_run_dir,
        run_id=plan.run_id,
        run_type=args.run_type,
        args=args,
        started_at=started_at,
        completed_at=completed_at,
        elapsed_sec=elapsed_sec,
        extra={
            "status": status,
            "suite_id": plan.suite_id,
            "planned_cases": plan.total_cases,
            "saved_cases": checkpoint["saved_cases"],
            "completed_cases": checkpoint["completed_cases"],
            "failed_cases": checkpoint["failed_cases"],
            "remaining_cases": checkpoint["remaining_cases"],
            "next_pending_index": next_pending,
        },
    )
    return row


def _metrics_for_plan(
    plan: "RunPlan",
    metrics_by_key: dict[tuple[str, str, int], dict[str, Any]],
) -> list[dict[str, Any]]:
    return [
        metrics_by_key[(plan.repo, plan.dataset, int(record.index))]
        for record in plan.records
        if (plan.repo, plan.dataset, int(record.index)) in metrics_by_key
    ]


def _remaining_case_count(plan: "RunPlan", suite_dir: Path, retry_errors: bool) -> int:
    combo_dir = suite_dir / plan.repo / plan.dataset
    latest = latest_case_metrics(read_jsonl(combo_dir / "case_metrics.jsonl"))
    return sum(
        not should_skip_recorded_case(
            latest.get((plan.repo, plan.dataset, int(record.index))),
            retry_errors=retry_errors,
        )
        for record in plan.records
    )


def _build_suite_rows(
    plans: list["RunPlan"],
    args: argparse.Namespace,
    model_alias: str,
    suite_dir: Path,
) -> list[dict[str, Any]]:
    rows = []
    for plan in plans:
        combo_dir = suite_dir / plan.repo / plan.dataset
        metrics = plan_case_metrics(
            read_jsonl(combo_dir / "case_metrics.jsonl"),
            repo=plan.repo,
            dataset=plan.dataset,
            indexes=(record.index for record in plan.records),
        )
        meta = _read_json(combo_dir / "run_meta.json", required=False)
        elapsed_sec = float(meta.get("elapsed_sec") or 0.0)
        rows.append(
            build_aggregate_scoreboard_row(
                run_id=plan.run_id,
                run_type=args.run_type,
                repo=plan.repo,
                dataset=plan.dataset,
                model_alias=model_alias,
                agent_nums=args.agent_nums,
                num_rounds=args.num_rounds,
                total_cases=plan.total_cases,
                case_metrics=metrics,
                elapsed_sec=elapsed_sec,
            )
        )
    return rows


def _rebuild_suite_case_metrics(plans: list["RunPlan"], suite_dir: Path) -> None:
    rows: list[dict[str, Any]] = []
    for plan in plans:
        combo_dir = suite_dir / plan.repo / plan.dataset
        rows.extend(
            plan_case_metrics(
                read_jsonl(combo_dir / "case_metrics.jsonl"),
                repo=plan.repo,
                dataset=plan.dataset,
                indexes=(record.index for record in plan.records),
            )
        )
    write_jsonl(suite_dir / "case_metrics.jsonl", rows)


def _repair_resume_jsonl_files(suite_dir: Path) -> None:
    repaired = []
    for path in sorted(suite_dir.rglob("*.jsonl")):
        if repair_jsonl_tail(path):
            repaired.append(str(path.relative_to(suite_dir)))
    if repaired:
        append_jsonl(
            suite_dir / "recovery_events.jsonl",
            {
                "timestamp": _utc_now(),
                "event": "repaired_truncated_jsonl_tail",
                "files": repaired,
            },
        )


def _suite_counts(plans: list["RunPlan"], suite_dir: Path) -> dict[str, int]:
    metrics: list[dict[str, Any]] = []
    total_cases = sum(plan.total_cases for plan in plans)
    for plan in plans:
        combo_dir = suite_dir / plan.repo / plan.dataset
        metrics.extend(
            plan_case_metrics(
                read_jsonl(combo_dir / "case_metrics.jsonl"),
                repo=plan.repo,
                dataset=plan.dataset,
                indexes=(record.index for record in plan.records),
            )
        )
    completed = sum(metric.get("status") in COMPLETED_CASE_STATUSES for metric in metrics)
    failed = sum(metric.get("status") == "error" for metric in metrics)
    return {
        "saved_cases": len(metrics),
        "completed_cases": completed,
        "failed_cases": failed,
        "remaining_cases": max(total_cases - len(metrics), 0),
    }


def _write_suite_checkpoint(
    *,
    suite_dir: Path,
    suite_id: str,
    status: str,
    total_cases: int,
    counts: dict[str, int],
    resume_count: int,
    last_event: dict[str, Any] | None = None,
) -> None:
    write_json(
        suite_dir / "checkpoint.json",
        {
            "version": 1,
            "suite_id": suite_id,
            "status": status,
            "updated_at": _utc_now(),
            "total_cases": total_cases,
            **counts,
            "resume_count": resume_count,
            "last_event": last_event,
        },
    )


def _resolve_resume_dir(value: str, output_root: str, run_type: str) -> Path:
    direct = Path(value).expanduser()
    candidates = [direct, run_dir_for(output_root, run_type, value)]
    for candidate in candidates:
        if (candidate / "run_meta.json").is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"Resume suite not found: {value}")


def _read_json(path: Path, *, required: bool = True) -> dict[str, Any]:
    if not path.exists():
        if required:
            raise FileNotFoundError(path)
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return payload


def _resume_signature(args: argparse.Namespace | Any) -> dict[str, Any]:
    llm_config = getattr(args, "llm_config", None)
    data_root = getattr(args, "data_root", None)
    return {
        "repos": [str(item).lower() for item in getattr(args, "repos", [])],
        "datasets": [canonical_dataset_name(item) for item in getattr(args, "datasets", [])],
        "data_root": str(Path(data_root).expanduser().resolve()) if data_root else None,
        "llm_config": str(Path(llm_config).expanduser().resolve()) if llm_config else None,
        "agent_nums": getattr(args, "agent_nums", None),
        "num_rounds": getattr(args, "num_rounds", None),
        "mode": getattr(args, "mode", None),
        "start_index": getattr(args, "start_index", None),
        "limit": getattr(args, "limit", None),
        "sample_percent": getattr(args, "sample_percent", None),
        "run_type": getattr(args, "run_type", None),
    }


def _validate_resume_args(args: argparse.Namespace, saved_meta: dict[str, Any]) -> None:
    saved_signature = saved_meta.get("resume_signature")
    if not isinstance(saved_signature, dict):
        saved_args = saved_meta.get("args")
        if not isinstance(saved_args, dict):
            raise ValueError("Resume metadata does not contain saved arguments")
        saved_signature = _resume_signature(argparse.Namespace(**saved_args))
    current_signature = _resume_signature(args)
    differences = {
        key: {"saved": saved_signature.get(key), "current": current_signature.get(key)}
        for key in current_signature
        if saved_signature.get(key) != current_signature.get(key)
    }
    if differences:
        details = "; ".join(
            f"{key}: saved={value['saved']!r} current={value['current']!r}"
            for key, value in differences.items()
        )
        raise ValueError(f"Resume arguments do not match the saved suite: {details}")
    if args.run_id and args.run_id != saved_meta.get("run_id"):
        raise ValueError(
            f"--run-id {args.run_id!r} does not match saved run_id {saved_meta.get('run_id')!r}"
        )


def _validate_saved_plan(current: dict[str, Any], saved: dict[str, Any]) -> None:
    if current.get("suite_id") != saved.get("suite_id"):
        raise ValueError("Resume plan suite_id does not match")
    current_runs = current.get("planned_runs") or []
    saved_runs = saved.get("planned_runs") or []
    if len(current_runs) != len(saved_runs):
        raise ValueError("Resume plan has a different number of repo/dataset runs")
    for current_run, saved_run in zip(current_runs, saved_runs):
        for key in ("repo", "dataset", "total_cases", "first_index", "last_index"):
            if current_run.get(key) != saved_run.get(key):
                raise ValueError(
                    f"Resume plan mismatch for {current_run.get('repo')}/{current_run.get('dataset')}: {key}"
                )
        saved_indexes = saved_run.get("record_indexes")
        if saved_indexes is not None and current_run.get("record_indexes") != saved_indexes:
            raise ValueError(
                f"Resume record indexes changed for {current_run.get('repo')}/{current_run.get('dataset')}"
            )


def _preflight_passed(suite_dir: Path) -> bool:
    summary = _read_json(suite_dir / "preflight" / "summary.json", required=False)
    return summary.get("status") in {"passed", "passed_with_failures"}


def _latest_pause_event(suite_dir: Path) -> dict[str, Any] | None:
    rows = read_jsonl(suite_dir / "pause_events.jsonl")
    return rows[-1] if rows else None


def _print_resume_hint(suite_dir: Path, event: dict[str, Any]) -> None:
    location = ""
    if event.get("repo") and event.get("dataset"):
        location = f" at {event['repo']}/{event['dataset']}[{event.get('index')}]"
    print(f"OpenAI quota or credits exhausted{location}; suite paused safely.")
    print(f"Saved suite outputs to: {suite_dir}")
    print(f"Resume after restoring credits: python3 run_full_experiment.py --resume {suite_dir}")


def _validate_selection_args(args: argparse.Namespace) -> None:
    if args.max_preflight_failures < 0:
        raise ValueError("--max-preflight-failures must be >= 0")
    if args.sample_percent is not None:
        if args.limit is not None:
            raise ValueError("--sample-percent and --limit are mutually exclusive")
        if args.sample_percent <= 0 or args.sample_percent > 100:
            raise ValueError("--sample-percent must be > 0 and <= 100")


class RunPlan:
    def __init__(
        self,
        *,
        suite_id: str,
        run_id: str,
        repo: str,
        dataset: str,
        repo_root: Path,
        available_records: int,
        total_cases: int,
        records: list[Any],
        sample_percent: float | None = None,
    ) -> None:
        self.suite_id = suite_id
        self.run_id = run_id
        self.repo = repo
        self.dataset = dataset
        self.repo_root = repo_root
        self.available_records = available_records
        self.total_cases = total_cases
        self.records = records
        self.sample_percent = sample_percent

    def asdict(self) -> dict[str, Any]:
        return {
            "suite_id": self.suite_id,
            "run_id": self.run_id,
            "repo": self.repo,
            "dataset": self.dataset,
            "repo_root": str(self.repo_root),
            "available_records": self.available_records,
            "total_cases": self.total_cases,
            "first_index": self.records[0].index if self.records else None,
            "last_index": self.records[-1].index if self.records else None,
            "record_indexes": [record.index for record in self.records],
            "sample_percent": self.sample_percent,
        }


class Progress:
    def __init__(self, total: int, *, mode: str) -> None:
        self.total = total
        self.mode = mode
        self.count = 0
        self.last_len = 0
        self.tqdm_bar = self._make_tqdm_bar(mode)
        if not self.tqdm_bar and mode != "none" and total:
            self._render("ready", "")

    def update(self, *, label: str, status: str) -> None:
        self.count += 1
        if self.tqdm_bar:
            self.tqdm_bar.set_postfix_str(f"{label} {status}"[:80])
            self.tqdm_bar.update(1)
            return
        if self.total and self.mode != "none":
            self._render(label, status)

    def close(self) -> None:
        if self.tqdm_bar:
            self.tqdm_bar.close()
        elif self.total and self.last_len:
            sys.stderr.write("\n")
            sys.stderr.flush()

    def _make_tqdm_bar(self, mode: str) -> Any | None:
        if mode not in {"auto", "tqdm"} or not self.total:
            return None
        try:
            from tqdm import tqdm
        except Exception:
            if mode == "tqdm":
                raise
            return None
        return tqdm(total=self.total, unit="case", dynamic_ncols=True)

    def _render(self, label: str, status: str) -> None:
        width = 28
        ratio = min(self.count / self.total, 1.0) if self.total else 1.0
        filled = int(width * ratio)
        bar = "#" * filled + "-" * (width - filled)
        percent = int(ratio * 100)
        message = f"\r[{bar}] {self.count}/{self.total} {percent:3d}% {label} {status}"
        padding = " " * max(self.last_len - len(message), 0)
        sys.stderr.write(message + padding)
        sys.stderr.flush()
        self.last_len = len(message)


def _print_plan(plans: Iterable[RunPlan], skipped: list[dict[str, Any]], suite_dir: Path) -> None:
    print(f"Suite output dir: {suite_dir}")
    for plan in plans:
        print(
            f"PLAN repo={plan.repo} dataset={plan.dataset} "
            f"cases={plan.total_cases} indexes={plan.records[0].index}..{plan.records[-1].index}"
        )
    for item in skipped:
        print(f"SKIP repo={item['repo']} dataset={item['dataset']} reason={item['reason']}")


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def main() -> int:
    return asyncio.run(main_async())


if __name__ == "__main__":
    raise SystemExit(main())
