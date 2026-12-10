#!/usr/bin/env python3
"""Run one DALA example inside Cost-Effective-Communication's Python environment."""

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
    parser = argparse.ArgumentParser(description="DALA single-case entrypoint.")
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


def load_generation_defaults(path: str | None) -> dict[str, Any]:
    if not path:
        raise RuntimeError("DALA requires an explicit llm_config")
    config_path = Path(path)
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    return dict(cfg.get("generation_defaults") or {})


def max_tokens_for_dataset(dataset: str) -> int:
    if dataset in {"mmlu", "mmlu_pro", "hotpotqa"}:
        return 128
    if dataset in {"gsm8k", "math500"}:
        return 256
    if dataset == "humaneval_plus":
        return 512
    return 256


def task_prompt(dataset: str, task: str) -> tuple[str, list[str]]:
    if dataset == "math500":
        return "Solve this math problem. End with the exact answer in \\boxed{...}.\n\n"+task,["arithmetic","planner","verifier"]
    if dataset in {"gsm8k", "math500"}:
        prompt = (
            "Solve the following math problem. "
            "Conclude your response with 'The answer is <number>'.\n\n"
            f"Problem: {task}\n"
        )
        return prompt, ["arithmetic", "planner", "verifier"]
    if dataset in {"mmlu", "mmlu_pro"}:
        prompt = f"Answer the multiple-choice question. Conclude with 'Answer: <letter>'.\n\n{task}\n"
        return prompt, ["knowledge", "generalist", "verifier"]
    if dataset == "hotpotqa":
        prompt = f"Answer the question using the provided context when present.\n\n{task}\n"
        return prompt, ["knowledge", "generalist", "verifier"]
    if dataset == "humaneval_plus":
        return task, ["coder", "architect", "tester"]
    raise ValueError(f"Unsupported DALA dataset {dataset!r}")


def run_case(request: dict[str, Any], repo_root: Path, experiments_root: Path) -> dict[str, Any]:
    src_root = repo_root / "src"
    for path in (experiments_root, src_root, repo_root):
        path_str = str(path)
        if path_str not in sys.path:
            sys.path.insert(0, path_str)

    from shared_utils.eval.semantic_runtime import prepare
    options = prepare(request, "dala", experiments_root)
    llm_config = resolve_path(request.get("llm_config"), base=experiments_root)
    generation_defaults = load_generation_defaults(llm_config)
    os.environ["DALA_LLM_CONFIG"] = str(llm_config)

    from dala.data.datamodule import Example
    from dala.models.dala_module import DALAConfig, DALALightningModule

    record = request["record"]
    dataset = record["dataset"]
    os.environ.setdefault("DALA_LLM_MAX_TOKENS", str(max_tokens_for_dataset(dataset)))
    task = record["input"]["task"]
    prompt, specialties = task_prompt(dataset, task)

    agent_nums = int(request.get("agent_nums", 1))
    num_rounds = int(request.get("num_rounds", 1))
    if agent_nums < 1:
        raise ValueError("agent_nums must be >= 1")
    if num_rounds < 1:
        raise ValueError("num_rounds must be >= 1")

    from shared_utils.eval.semantic_runtime import seed_torch, checkpoint_path, sha256
    seed_torch(request)
    backend_kwargs = {"config_path": llm_config}
    specialties = (specialties * ((agent_nums // len(specialties)) + 1))[:agent_nums]
    cfg = DALAConfig(
        n_agents=agent_nums,
        mechanism="second_price",
        max_rounds=num_rounds,
        top_k=1,
        budget=int(request.get("budget", 1024)),
        backend="shared",
        backend_kwargs=backend_kwargs,
        specialties=specialties,
    )
    module = DALALightningModule(cfg)
    if request.get("phase") != "train":
        import torch
        p = checkpoint_path(request, experiments_root)
        state = torch.load(p, map_location="cpu", weights_only=True)
        if state.get("method") != "dala" or not state.get("trained") or state.get("mock"):
            raise ValueError("DALA requires a trained, non-mock alpha policy")
        if state.get("protocol") != request['_semantic_config']['protocol'] or state.get("dataset") != dataset:
            raise ValueError("DALA checkpoint protocol/task mismatch")
        module.load_state_dict({"alpha": state["alpha"]}, strict=True)
        module.eval()
        controller = {"checkpoint":str(p), "sha256":sha256(p), "training":state["training"]}
    else:
        controller = {"phase":"train"}
    dataset_max_tokens = int(os.environ["DALA_LLM_MAX_TOKENS"])
    for agent in module.agents:
        if generation_defaults.get("temperature") is not None:
            agent.config.temperature = float(generation_defaults["temperature"])
        if generation_defaults.get("max_tokens") is not None:
            agent.config.max_tokens = min(int(generation_defaults["max_tokens"]), dataset_max_tokens)
        else:
            agent.config.max_tokens = min(agent.config.max_tokens, dataset_max_tokens)

    if request.get("phase") == "train":
        from shared_utils.eval.train_controller import train_dala
        return train_dala(module, request, experiments_root, task_prompt, _dala_task_name)

    ex = Example(
        id=f"{dataset}-{record['index']}",
        prompt=prompt,
        answer=str(record["target"]),
        task=_dala_task_name(dataset),
        meta=record.get("metadata", {}),
    )
    out = module.run_example(ex)
    return {
        "raw_answer": [out["prediction"]],
        "metadata": {
            "controller":controller,
            "alpha":module.alpha.detach().cpu().tolist(),
            "mechanism": cfg.mechanism,
            "backend": cfg.backend,
            "agent_specialties": specialties,
            "dala_correct": out["correct"],
            "dala_tokens": out["tokens"],
            "dala_rounds": out["rounds"],
            "per_agent_tokens": out["per_agent_tokens"],
            "repo_python": sys.executable,
            "llm_config": os.environ.get("DALA_LLM_CONFIG"),
        },
    }


def _dala_task_name(dataset: str) -> str:
    if dataset in {"mmlu", "mmlu_pro"}:
        return "mmlu"
    if dataset in {"gsm8k", "math500"}:
        return "gsm8k"
    if dataset == "humaneval_plus":
        return "humaneval"
    return dataset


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
