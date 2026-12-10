#!/usr/bin/env python3
"""Run one dataset example through one repository adapter."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from dataclasses import asdict
from pathlib import Path

from shared_utils.eval.adapters import get_adapter
from shared_utils.eval.adapters.base import resolve_graph_mode
from shared_utils.eval.datasets import SUPPORTED_DATASETS, canonical_dataset_name, load_eval_record
from shared_utils.eval.run_logging import (
    debug_dir_for,
    make_run_id,
    model_alias_from_config,
    run_dir_for,
    write_single_case_run,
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
    parser = argparse.ArgumentParser(description="Run a single shared eval case.")
    parser.add_argument("--repo", required=True, choices=sorted(REPO_DIRS))
    parser.add_argument("--repo-root", default=None)
    parser.add_argument(
        "--dataset",
        required=True,
        help=(
            "Shared dataset name. Supported canonical names: "
            f"{', '.join(SUPPORTED_DATASETS)}. Aliases like mmlu-pro, MATH-500, "
            "HotpotQA and HumanEval+ are accepted."
        ),
    )
    parser.add_argument(
        "--data-root",
        default=None,
        help="Shared dataset root. Defaults to shared_utils/eval/datasets/shared under the experiments root.",
    )
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--llm-config", default=None)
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
        help=(
            "Repo subprocess GPU policy. auto respects an existing CUDA_VISIBLE_DEVICES; "
            "force-auto overrides it; cpu hides CUDA; none leaves env unchanged."
        ),
    )
    parser.add_argument("--output", default=None)
    parser.add_argument(
        "--save-run",
        action="store_true",
        help="Write SCOREBOARD.csv, case_metrics.jsonl, run_meta.json and debug_logs/.",
    )
    parser.add_argument("--run-type", choices=["smoke", "eval"], default="smoke")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--output-root", default="outputs")
    return parser.parse_args()


async def main_async() -> int:
    args = parse_args()
    args.mode = resolve_graph_mode(args.mode, args.agent_nums)
    repo_root = Path(args.repo_root) if args.repo_root else EXPERIMENTS_ROOT / REPO_DIRS[args.repo]

    dataset = canonical_dataset_name(args.dataset)
    record = load_eval_record(dataset, args.index, repo_root=repo_root, data_root=args.data_root)
    adapter = get_adapter(args.repo, repo_root=repo_root)
    run_dir = None
    debug_dir = None
    run_id = args.run_id
    if args.save_run:
        model_alias = model_alias_from_config(args.llm_config)
        run_id = run_id or make_run_id(
            run_type=args.run_type,
            repo=args.repo,
            dataset=dataset,
            model_alias=model_alias,
            agent_nums=args.agent_nums,
            num_rounds=args.num_rounds,
            index=args.index,
        )
        run_dir = run_dir_for(args.output_root, args.run_type, run_id)
        debug_dir = debug_dir_for(run_dir)

    started_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    started = time.perf_counter()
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
    elapsed_sec = time.perf_counter() - started
    completed_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    payload = asdict(result)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.save_run and run_dir and run_id:
        write_single_case_run(
            run_dir=run_dir,
            run_id=run_id,
            run_type=args.run_type,
            result=result,
            args=args,
            started_at=started_at,
            completed_at=completed_at,
            elapsed_sec=elapsed_sec,
        )
        print(f"Saved run outputs to: {run_dir}")
    return 0


def main() -> int:
    return asyncio.run(main_async())


if __name__ == "__main__":
    raise SystemExit(main())
