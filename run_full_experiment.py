#!/usr/bin/env python3
"""Run a full cross-repository experiment as one eval suite."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


EXPERIMENTS_ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run all supported repositories on all shared datasets. "
            "The selected case limit or percentage is applied independently to "
            "each repository/dataset combination, "
            "and all outputs are written under one suite directory."
        )
    )
    parser.add_argument("--agent-nums", type=int, default=None, help="Number of agents per case.")
    parser.add_argument("--num-rounds", type=int, default=None, help="Reasoning rounds per case.")
    parser.add_argument(
        "--mode",
        choices=["auto", "DirectAnswer", "FullConnected"],
        default=None,
        help="auto selects DirectAnswer for one agent and FullConnected for multiple agents.",
    )
    selection = parser.add_mutually_exclusive_group(required=False)
    selection.add_argument(
        "--percent",
        "--sample-percent",
        dest="sample_percent",
        type=float,
        help=(
            "Percentage of available cases to run for each repository/dataset "
            "combination. Must be > 0 and <= 100."
        ),
    )
    selection.add_argument(
        "--samples-per-dataset",
        "--limit",
        dest="limit",
        type=int,
        help=(
            "Maximum cases to run for each repository/dataset combination. "
            "For example, 100 schedules at most 100 cases for every repository "
            "on every dataset."
        ),
    )
    parser.add_argument("--llm-config", default=None, help="Path to shared_utils/llm_configs/*.json.")
    parser.add_argument("--max-time", type=int, default=None, help="Per-case timeout passed to repo adapters.")
    parser.add_argument(
        "--gpu-policy",
        choices=["auto", "force-auto", "cpu", "none"],
        default=None,
        help="Repo subprocess GPU policy.",
    )
    parser.add_argument("--run-type", choices=["smoke", "eval"], default=None)
    parser.add_argument("--run-id", default=None, help="Optional explicit suite id.")
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--progress", choices=["auto", "plain", "tqdm", "none"], default=None)
    parser.add_argument(
        "--resume",
        default=None,
        help="Resume an existing suite directory using its saved arguments and plan.",
    )
    parser.add_argument(
        "--retry-errors",
        action="store_true",
        help="Retry previously recorded error cases while resuming.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Write and print the plan without running cases.")
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        default=None,
        help="Stop on the first case failure.",
    )
    parser.add_argument(
        "--skip-preflight",
        action="store_true",
        default=None,
        help="Skip the default per-combination preflight.",
    )
    parser.add_argument(
        "--max-preflight-failures",
        type=int,
        default=None,
        help=(
            "Continue when no more than this many preflight combinations fail. "
            "Defaults to 0."
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    saved_args: dict[str, object] = {}
    resume_dir: Path | None = None
    if args.resume:
        resume_dir = Path(args.resume).expanduser().resolve()
        meta_path = resume_dir / "run_meta.json"
        if not meta_path.is_file():
            raise SystemExit(f"Resume metadata not found: {meta_path}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        saved_args = meta.get("args") or {}
        if not isinstance(saved_args, dict):
            raise SystemExit(f"Invalid saved args in {meta_path}")

    args.agent_nums = _saved_or_default(args.agent_nums, saved_args, "agent_nums", None)
    args.num_rounds = _saved_or_default(args.num_rounds, saved_args, "num_rounds", None)
    args.mode = _saved_or_default(args.mode, saved_args, "mode", "auto")
    args.llm_config = _saved_or_default(args.llm_config, saved_args, "llm_config", None)
    args.max_time = _saved_or_default(args.max_time, saved_args, "max_time", 120)
    args.gpu_policy = _saved_or_default(args.gpu_policy, saved_args, "gpu_policy", "auto")
    args.run_type = _saved_or_default(args.run_type, saved_args, "run_type", "eval")
    args.output_root = _saved_or_default(args.output_root, saved_args, "output_root", "outputs")
    args.progress = _saved_or_default(args.progress, saved_args, "progress", "auto")
    args.fail_fast = bool(_saved_or_default(args.fail_fast, saved_args, "fail_fast", False))
    args.skip_preflight = bool(
        _saved_or_default(args.skip_preflight, saved_args, "skip_preflight", False)
    )
    args.max_preflight_failures = int(
        _saved_or_default(
            args.max_preflight_failures,
            saved_args,
            "max_preflight_failures",
            0,
        )
    )
    if args.limit is None and args.sample_percent is None:
        args.limit = saved_args.get("limit") if saved_args else None
        args.sample_percent = saved_args.get("sample_percent") if saved_args else None

    if args.agent_nums is None or args.num_rounds is None or args.llm_config is None:
        raise SystemExit("--agent-nums, --num-rounds and --llm-config are required for a new run")
    if not args.resume and args.limit is None and args.sample_percent is None:
        raise SystemExit("Choose --samples-per-dataset/--limit or --percent for a new run")
    if args.agent_nums < 1:
        raise SystemExit("--agent-nums must be >= 1")
    if args.num_rounds < 1:
        raise SystemExit("--num-rounds must be >= 1")
    if args.sample_percent is not None and (
        args.sample_percent <= 0 or args.sample_percent > 100
    ):
        raise SystemExit("--percent must be > 0 and <= 100")
    if args.limit is not None and args.limit <= 0:
        raise SystemExit("--samples-per-dataset must be >= 1")
    if args.max_preflight_failures < 0:
        raise SystemExit("--max-preflight-failures must be >= 0")

    cmd = [
        sys.executable,
        "shared_utils/eval/scripts/run_full_eval.py",
        "--llm-config",
        args.llm_config,
        "--agent-nums",
        str(args.agent_nums),
        "--num-rounds",
        str(args.num_rounds),
        "--mode",
        args.mode,
        "--max-time",
        str(args.max_time),
        "--gpu-policy",
        args.gpu_policy,
        "--run-type",
        args.run_type,
        "--output-root",
        args.output_root,
        "--progress",
        args.progress,
        "--max-preflight-failures",
        str(args.max_preflight_failures),
    ]
    if resume_dir is not None:
        saved_repos = saved_args.get("repos")
        saved_datasets = saved_args.get("datasets")
        if isinstance(saved_repos, list) and saved_repos:
            cmd.extend(["--repos", *[str(repo) for repo in saved_repos]])
        if isinstance(saved_datasets, list) and saved_datasets:
            cmd.extend(["--datasets", *[str(dataset) for dataset in saved_datasets]])
        cmd.extend(["--resume", str(resume_dir)])
    if args.limit is not None:
        cmd.extend(["--limit", str(args.limit)])
    else:
        cmd.extend(["--sample-percent", str(args.sample_percent)])
    if args.run_id:
        cmd.extend(["--run-id", args.run_id])
    if args.dry_run:
        cmd.append("--dry-run")
    if args.fail_fast:
        cmd.append("--fail-fast")
    if args.skip_preflight:
        cmd.append("--skip-preflight")
    if args.retry_errors:
        cmd.append("--retry-errors")

    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        str(EXPERIMENTS_ROOT)
        if not existing_pythonpath
        else f"{EXPERIMENTS_ROOT}{os.pathsep}{existing_pythonpath}"
    )
    print("Running:", " ".join(cmd), flush=True)
    completed = subprocess.run(cmd, cwd=EXPERIMENTS_ROOT, env=env)
    return completed.returncode


def _saved_or_default(
    current: object,
    saved_args: dict[str, object],
    key: str,
    default: object,
) -> object:
    if current is not None:
        return current
    if key in saved_args:
        return saved_args[key]
    return default


if __name__ == "__main__":
    raise SystemExit(main())
