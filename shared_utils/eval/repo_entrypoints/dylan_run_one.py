#!/usr/bin/env python3
"""Run one DyLAN example inside DyLAN's own Python environment."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import random
import sys
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DyLAN single-case entrypoint.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--experiments-root", required=True)
    return parser.parse_args()


def resolve_path(path: str | None, *, base: Path) -> str | None:
    if not path:
        return None
    candidate = Path(path)
    if candidate.is_absolute():
        return str(candidate)
    return str((base / candidate).resolve())


def task_defaults(dataset: str) -> tuple[str, list[str]]:
    if dataset in {"gsm8k", "math500"}:
        return "math_exp", ["Assistant"]
    if dataset in {"mmlu", "mmlu_pro"}:
        return "single_choice", ["Assistant"]
    if dataset in {"hotpotqa", "humaneval_plus"}:
        return "open-ended", ["Assistant"]
    raise ValueError(f"Unsupported DyLAN dataset {dataset!r}")


def max_tokens_for_dataset(dataset: str) -> int:
    if dataset in {"mmlu", "mmlu_pro", "hotpotqa"}:
        return 128
    if dataset in {"gsm8k", "math500"}:
        # Qwen's worked solutions can exceed 256 tokens.  Truncation before
        # the final answer makes DyLAN's numeric parser select an intermediate
        # value and can create a false consensus across agents.
        return 512
    if dataset == "humaneval_plus":
        return 512
    return 256


def first_completion(completions: list[list[str | None]]) -> str | None:
    for agent_completions in completions:
        for completion in agent_completions:
            if completion:
                return completion
    return None


def run_case(request: dict[str, Any], repo_root: Path, experiments_root: Path) -> dict[str, Any]:
    demo_root = repo_root / "code" / "demo"
    for path in (experiments_root, repo_root, demo_root):
        path_str = str(path)
        if path_str not in sys.path:
            sys.path.insert(0, path_str)

    from shared_utils.eval.semantic_runtime import prepare
    options = prepare(request, "dylan", experiments_root)
    llm_config = resolve_path(request.get("llm_config"), base=experiments_root)
    if llm_config:
        os.environ["DYLAN_LLM_CONFIG"] = llm_config
    else:
        raise RuntimeError("DyLAN requires an explicit llm_config")

    if options.get("native_code_pipeline"):
        return run_native_code(request, repo_root, experiments_root, llm_config, options)
    from LLMLP import LLMLP

    record = request["record"]
    dataset = record["dataset"]
    os.environ.setdefault("DYLAN_LLM_MAX_TOKENS", str(max_tokens_for_dataset(dataset)))
    qtype, default_roles = task_defaults(dataset)
    agent_nums = int(request.get("agent_nums", 1))
    num_rounds = int(request.get("num_rounds", 1))
    if agent_nums < 1:
        raise ValueError("agent_nums must be >= 1")
    if num_rounds < 1:
        raise ValueError("num_rounds must be >= 1")

    random.seed(request["seed"])
    roles = options["roles"]
    if len(roles) != agent_nums: raise ValueError("DyLAN role/agent count mismatch")
    model_name = Path(llm_config).stem
    llmlp = LLMLP(
        model_name,
        agents=agent_nums,
        agent_roles=roles,
        rounds=num_rounds,
        activation="listwise",
        qtype=qtype,
        mtype=model_name,
    )

    llmlp.zero_grad()
    result, response_count, completions, prompt_tokens, completion_tokens = llmlp.forward(record["input"]["task"])
    importance = llmlp.backward(result)

    raw_answer = result or first_completion(completions)
    return {
        "raw_answer": [raw_answer],
        "metadata": {
            "qtype": qtype,
            "role_source":options["role_source"],
            "actual_agent_nums":len(roles),
            "agent_roles": roles,
            "response_count": response_count,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "completions": completions,
            "importance": importance,
            "repo_python": sys.executable,
            "llm_config": os.environ.get("DYLAN_LLM_CONFIG"),
        },
    }


def run_native_code(request, repo_root, experiments_root, llm_config, options):
    code_root = repo_root / "code" / "HumanEval"
    sys.path.insert(0, str(code_root))
    from CoLLMLP import CoLLMLP
    record = request["record"]
    entry = record["metadata"].get("entry_point")
    if not entry: raise ValueError("HumanEval+ entry_point is required")
    roles, judges = options["roles"], options["judges"]
    model = Path(llm_config).stem
    # The native HumanEval neurons only accept these legacy model-type labels.
    # Their generate_answer wrapper uses DYLAN_LLM_CONFIG for the actual request,
    # so this label selects the supported neuron path without changing Qwen.
    network = CoLLMLP(model, len(roles), roles, len(judges), judges,
                     request["num_rounds"], "listwise", "code_completion", "gpt-3.5-turbo")
    network.zero_grad()
    answer, calls, completions, pt, ct, tests = network.forward(record["input"]["task"], entry)
    importance = network.backward(answer, record["input"]["task"], entry)
    return {"raw_answer":[answer], "metadata":{"agent_roles":roles,"judge_roles":judges,
            "role_source":options["role_source"],"native_pipeline":"CoLLMLP",
            "importance":importance,"generated_tests":tests,"response_count":calls,
            "prompt_tokens":pt,"completion_tokens":ct,"completions":completions,
            "actual_agent_nums":len(roles),"actual_judge_nums":len(judges)}}


def main() -> int:
    args = parse_args()
    request = json.loads(Path(args.input).read_text(encoding="utf-8"))
    repo_root = Path(args.repo_root).resolve()
    experiments_root = Path(args.experiments_root).resolve()

    captured_stdout = io.StringIO()
    captured_stderr = io.StringIO()
    try:
        with contextlib.redirect_stdout(captured_stdout), contextlib.redirect_stderr(captured_stderr):
            result = run_case(request, repo_root, experiments_root)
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


if __name__ == "__main__":
    raise SystemExit(main())
