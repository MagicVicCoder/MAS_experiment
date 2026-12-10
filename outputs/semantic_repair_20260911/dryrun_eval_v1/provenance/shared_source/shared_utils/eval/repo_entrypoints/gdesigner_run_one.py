#!/usr/bin/env python3
"""Run one GDesigner example inside GDesigner's own Python environment."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import io
import json
import os
import sys
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GDesigner single-case entrypoint.")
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
    if dataset in {"mmlu", "mmlu_pro"}:
        return "mmlu", "AnalyzeAgent", "FinalRefer"
    if dataset == "hotpotqa":
        return "hotpotqa", "AnalyzeAgent", "FinalRefer"
    raise ValueError(f"Unsupported GDesigner dataset {dataset!r}")


def graph_kwargs(mode: str, n_agents: int, domain: str) -> dict[str, Any]:
    if mode in {"FullConnected", "MethodDefault"}:
        fixed_spatial_masks = [[1 if i != j else 0 for i in range(n_agents)] for j in range(n_agents)]
        fixed_temporal_masks = [[1 for _ in range(n_agents)] for _ in range(n_agents)]
        return {
            "fixed_spatial_masks": fixed_spatial_masks,
            "fixed_temporal_masks": fixed_temporal_masks,
        }

    if mode != "DirectAnswer" or n_agents != 1:
        raise ValueError(f"Unsupported GDesigner mode/agent combination: mode={mode!r}, agent_nums={n_agents}")

    role = "Knowlegable Expert"
    if domain == "gsm8k":
        role = "Math Solver"
    elif domain == "humaneval":
        role = "Programming Expert"
    elif domain == "hotpotqa":
        role = "Knowlegable Expert"
    return {
        "fixed_spatial_masks": [[0]],
        "fixed_temporal_masks": [[0]],
        "node_kwargs": [{"role": role}],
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
    options = prepare(request, "gdesigner", experiments_root)
    llm_config = resolve_path(request.get("llm_config"), base=experiments_root)
    if llm_config:
        os.environ["GDESIGNER_LLM_CONFIG"] = llm_config
        if Path(llm_config).name == "mock_llm.json":
            os.environ.setdefault("GDESIGNER_USE_MOCK_EMBEDDINGS", "1")

    record = request["record"]
    dataset = record["dataset"]
    os.environ.setdefault("GDESIGNER_LLM_MAX_TOKENS", str(max_tokens_for_dataset(dataset)))
    domain, agent_name, decision_method = task_defaults(dataset)
    import_required_modules(domain=domain, agent_name=agent_name, decision_method=decision_method)

    from GDesigner.graph.graph import Graph

    agent_nums = int(request.get("agent_nums", 1))
    mode = str(request.get("mode", "DirectAnswer"))
    num_rounds = int(request.get("num_rounds", 1))
    max_time = int(request.get("max_time", 120))

    from shared_utils.eval.semantic_runtime import seed_torch, restore_graph, graph_metadata
    seed_torch(request)
    agent_names = [agent_name for _ in range(agent_nums)]
    graph = Graph(
        domain=domain,
        llm_name=Path(llm_config).stem if llm_config else "configured",
        agent_names=agent_names,
        decision_method=decision_method,
        optimized_spatial=True,
        optimized_temporal=False,
        **graph_kwargs(mode, len(agent_names), domain),
    )
    controller = restore_graph(graph, request, "gdesigner", experiments_root)
    if request.get("phase") == "train":
        from shared_utils.eval.train_controller import train_graph
        return await train_graph(graph, request, "gdesigner", experiments_root)
    raw_answer, _log_probs = await graph.arun(
        input=record["input"],
        num_rounds=num_rounds,
        max_time=max_time,
    )
    return {
        "raw_answer": raw_answer,
        "metadata": {
            **graph_metadata(graph, controller),
            "domain": domain,
            "agent_names": agent_names,
            "decision_method": decision_method,
            "repo_python": sys.executable,
            "llm_config": os.environ.get("GDESIGNER_LLM_CONFIG"),
        },
    }


def import_required_modules(*, domain: str, agent_name: str, decision_method: str) -> None:
    import GDesigner.llm.gpt_chat  # noqa: F401

    if domain == "gsm8k":
        import GDesigner.prompt.gsm8k_prompt_set  # noqa: F401
    elif domain == "humaneval":
        import GDesigner.prompt.humaneval_prompt_set  # noqa: F401
    elif domain == "mmlu":
        import GDesigner.prompt.mmlu_prompt_set  # noqa: F401
    elif domain == "hotpotqa":
        import GDesigner.prompt.hotpotqa_prompt_set  # noqa: F401
    else:
        raise ValueError(f"Unsupported GDesigner domain {domain!r}")

    if agent_name == "MathSolver":
        import GDesigner.agents.math_solver  # noqa: F401
    elif agent_name == "CodeWriting":
        import GDesigner.agents.code_writing  # noqa: F401
    elif agent_name == "AnalyzeAgent":
        import GDesigner.agents.analyze_agent  # noqa: F401
    else:
        raise ValueError(f"Unsupported GDesigner agent {agent_name!r}")

    if decision_method in {"FinalRefer", "FinalDirect", "FinalWriteCode", "FinalMajorVote"}:
        import GDesigner.agents.final_decision  # noqa: F401
    else:
        raise ValueError(f"Unsupported GDesigner decision method {decision_method!r}")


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
