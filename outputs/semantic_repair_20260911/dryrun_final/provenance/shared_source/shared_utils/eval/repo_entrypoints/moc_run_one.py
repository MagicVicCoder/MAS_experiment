#!/usr/bin/env python3
"""Run one MOC example inside MOC's own Python environment."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import io
import json
import os
import random
import sys
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MOC single-case entrypoint.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--experiments-root", required=True)
    return parser.parse_args()


def task_defaults(dataset: str) -> tuple[str, str, str]:
    if dataset in {"gsm8k", "math500"}:
        return "gsm8k", "MathSolver", "FinalRefer"
    if dataset == "humaneval_plus":
        return "humaneval", "CodeWriting", "FinalWriteCode"
    if dataset == "mmlu":
        return "mmlu", "AnalyzeAgent", "FinalRefer"
    if dataset == "mmlu_pro":
        return "mmlu_pro", "AnalyzeAgent", "FinalRefer"
    if dataset == "hotpotqa":
        return "hotpotqa", "AnalyzeAgent", "FinalRefer"
    raise ValueError(f"Unsupported MOC dataset {dataset!r}")


def graph_kwargs(mode: str, n_agents: int) -> dict[str, Any]:
    if mode == "DirectAnswer":
        mode = "Chain"

    if mode == "FullConnected":
        order = list(range(n_agents))
        random.Random(42).shuffle(order)
        pos = {node: index for index, node in enumerate(order)}
        fixed_spatial_masks = [
            [1 if i != j and pos[i] < pos[j] else 0 for j in range(n_agents)]
            for i in range(n_agents)
        ]
        fixed_temporal_masks = [[1 if i == j else 0 for j in range(n_agents)] for i in range(n_agents)]
    elif mode == "Random":
        order = list(range(n_agents))
        random.Random(42).shuffle(order)
        pos = {node: index for index, node in enumerate(order)}
        fixed_spatial_masks = [
            [1 if i != j and pos[i] < pos[j] else 0 for j in range(n_agents)]
            for i in range(n_agents)
        ]
        fixed_temporal_masks = [[1 if i == j else 0 for j in range(n_agents)] for i in range(n_agents)]
    elif mode == "Chain":
        fixed_spatial_masks = [[1 if i == j + 1 else 0 for i in range(n_agents)] for j in range(n_agents)]
        fixed_temporal_masks = [[1 if i == j else 0 for j in range(n_agents)] for i in range(n_agents)]
    else:
        raise ValueError(f"Unsupported MOC graph mode {mode!r}")

    return {
        "fixed_spatial_masks": fixed_spatial_masks,
        "fixed_temporal_masks": fixed_temporal_masks,
    }


def resolve_path(path: str | None, *, base: Path) -> str | None:
    if not path:
        return None
    candidate = Path(path)
    if candidate.is_absolute():
        return str(candidate)
    return str((base / candidate).resolve())


def max_tokens_for_dataset(dataset: str) -> int:
    if dataset in {"mmlu", "mmlu_pro", "hotpotqa"}:
        return 128
    if dataset in {"gsm8k", "math500"}:
        return 256
    if dataset == "humaneval_plus":
        return 512
    return 256


async def run_case(request: dict[str, Any], repo_root: Path, experiments_root: Path) -> dict[str, Any]:
    for path in (experiments_root, repo_root):
        path_str = str(path)
        if path_str not in sys.path:
            sys.path.insert(0, path_str)

    from shared_utils.eval.semantic_runtime import prepare
    options = prepare(request, "moc", experiments_root)
    llm_config = resolve_path(request.get("llm_config"), base=experiments_root)
    if llm_config:
        os.environ["MOC_LLM_CONFIG"] = llm_config
        if Path(llm_config).name == "mock_llm.json":
            os.environ.setdefault("MOC_USE_MOCK_EMBEDDINGS", "1")

    record = request["record"]
    dataset = record["dataset"]
    os.environ.setdefault("MOC_LLM_MAX_TOKENS", str(max_tokens_for_dataset(dataset)))
    domain, agent_name, decision_method = task_defaults(dataset)
    import_required_modules(domain=domain, agent_name=agent_name, decision_method=decision_method)

    from src.graph.graph import Graph

    agent_nums = int(request.get("agent_nums", 1))
    mode = str(request.get("mode", "Chain"))
    num_rounds = int(request.get("num_rounds", 1))
    max_time = int(request.get("max_time", 120))

    from src.graph.semantic_topology import topology
    from shared_utils.eval.semantic_runtime import seed_torch, graph_metadata
    seed_torch(request)
    os.environ["MOC_SUMMARY_CONFIG"] = str((experiments_root / options["summary_config"]).resolve())
    agent_names = [agent_name for _ in range(agent_nums)]
    graph = Graph(
        domain=domain,
        llm_name=Path(llm_config).stem if llm_config else "configured",
        agent_names=agent_names,
        decision_method=decision_method,
        use_neighbor_summary=True,
        neighbor_hops=options["neighbor_hops"],
        ism_r=options["ism_r"],
        ism_epsilon=options["ism_epsilon"],
        ism_kppa=options["ism_kppa"],
        use_cot=True,
        **topology(len(agent_names), options["topology"], options["edge_density"], options["random_dag_seed"]),
    )
    raw_answer, _log_probs = await graph.arun(
        input=record["input"],
        num_rounds=num_rounds,
        max_time=max_time,
    )
    return {
        "raw_answer": raw_answer,
        "metadata": {
            **graph_metadata(graph, {"type":"ISM", "trained":False}),
            "moc_settings":options,
            "summary_calls":getattr(graph,"summary_calls",0),
            "domain": domain,
            "agent_names": agent_names,
            "decision_method": decision_method,
            "repo_python": sys.executable,
            "llm_config": os.environ.get("MOC_LLM_CONFIG"),
        },
    }


def import_required_modules(*, domain: str, agent_name: str, decision_method: str) -> None:
    import src.llm.gpt_chat  # noqa: F401

    if domain == "gsm8k":
        import src.prompt.gsm8k_prompt_set  # noqa: F401
    elif domain == "aqua":
        import src.prompt.aqua_prompt_set  # noqa: F401
    elif domain == "humaneval":
        import src.prompt.humaneval_prompt_set  # noqa: F401
    elif domain == "mmlu":
        import src.prompt.mmlu_prompt_set  # noqa: F401
    elif domain == "mmlu_pro":
        import src.prompt.mmlu_pro_prompt_set  # noqa: F401
    elif domain == "hotpotqa":
        import src.prompt.hotpotqa_prompt_set  # noqa: F401
    else:
        raise ValueError(f"Unsupported MOC domain {domain!r}")

    if agent_name == "MathSolver":
        import src.agents.math_solver  # noqa: F401
    elif agent_name == "CodeWriting":
        import src.agents.code_writing  # noqa: F401
    elif agent_name == "AnalyzeAgent":
        import src.agents.analyze_agent  # noqa: F401
    else:
        raise ValueError(f"Unsupported MOC agent {agent_name!r}")

    if decision_method in {"FinalRefer", "FinalWriteCode", "FinalMajorVote"}:
        import src.agents.final_decision  # noqa: F401
    else:
        raise ValueError(f"Unsupported MOC decision method {decision_method!r}")


async def main_async() -> int:
    args = parse_args()
    request = json.loads(Path(args.input).read_text(encoding="utf-8"))
    repo_root = Path(args.repo_root).resolve()
    experiments_root = Path(args.experiments_root).resolve()

    captured_stdout = io.StringIO()
    captured_stderr = io.StringIO()
    try:
        with contextlib.redirect_stdout(captured_stdout), contextlib.redirect_stderr(captured_stderr):
            result = await run_case(request, repo_root, experiments_root)
    except Exception:
        sys.stdout.write(captured_stdout.getvalue())
        sys.stderr.write(captured_stderr.getvalue())
        raise

    result["logs"] = {
        "stdout": captured_stdout.getvalue(),
        "stderr": captured_stderr.getvalue(),
    }
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


def main() -> int:
    return asyncio.run(main_async())


if __name__ == "__main__":
    raise SystemExit(main())
