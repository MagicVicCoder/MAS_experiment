"""AGP adapter for shared evaluation scripts.

The controller process should not import AGP directly. AGP runs in its own
./.conda_env, so this adapter starts a subprocess and exchanges JSON.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any

from shared_utils.eval.adapters.base import (
    SingleCaseResult,
    configure_case_debug_env,
    extract_prediction,
    prediction_is_correct,
    resolve_graph_mode,
    run_repo_subprocess,
    temporary_case_directory,
    write_case_debug_artifacts,
)
from shared_utils.eval.datasets import EvalRecord
from shared_utils.eval.resources import build_repo_env


class AGPAdapter:
    repo_name = "agp"

    def __init__(self, *, repo_root: str | Path):
        self.repo_root = Path(repo_root).resolve()
        self.experiments_root = self.repo_root.parent
        self.python = self.repo_root / ".conda_env" / "bin" / "python"
        self.entrypoint = self.experiments_root / "shared_utils" / "eval" / "repo_entrypoints" / "agp_run_one.py"

    async def run_single_case(
        self,
        record: EvalRecord,
        *,
        llm_config: str | None = None,
        agent_nums: int = 1,
        num_rounds: int = 1,
        mode: str = "auto",
        max_time: int = 120,
        gpu_policy: str = "auto",
        debug_dir: str | Path | None = None,
        **_: Any,
    ) -> SingleCaseResult:
        if not self.python.exists():
            raise FileNotFoundError(f"AGP python not found: {self.python}")
        if not self.entrypoint.exists():
            raise FileNotFoundError(f"AGP entrypoint not found: {self.entrypoint}")

        mode = resolve_graph_mode(mode, agent_nums)
        request = {
            "record": {
                "dataset": record.dataset,
                "index": record.index,
                "input": record.input,
                "target": record.target,
                "metadata": record.metadata,
            },
            "method_config": _.get("method_config") or os.environ.get("SHARED_METHOD_CONFIG"),
            "llm_config": llm_config,
            "agent_nums": agent_nums,
            "num_rounds": num_rounds,
            "mode": mode,
            "max_time": max_time,
        }

        with temporary_case_directory(self.experiments_root, prefix="agp_single_case_") as tmpdir:
            request_path = tmpdir / "request.json"
            result_path = tmpdir / "result.json"
            request_path.write_text(json.dumps(request, ensure_ascii=False), encoding="utf-8")
            # The repository process only needs a tiny local embedding model;
            # LLM inference is served over HTTP.  Keeping auto on CPU avoids
            # competing with vLLM and a PyTorch/CUDA thread teardown hang.
            resource_policy = "cpu" if gpu_policy == "auto" else gpu_policy
            env, resource_decision = build_repo_env(
                self.repo_name,
                base_env=dict(os.environ),
                policy=resource_policy,
            )
            configure_case_debug_env(env, debug_dir, record)

            returncode, stdout_text, stderr_text, timed_out = await run_repo_subprocess(
                [
                    str(self.python), str(self.entrypoint),
                    "--input", str(request_path),
                    "--output", str(result_path),
                    "--repo-root", str(self.repo_root),
                    "--experiments-root", str(self.experiments_root),
                ],
                env=env,
                timeout=max_time,
                temp_dir=tmpdir,
            )
            if timed_out:
                write_case_debug_artifacts(
                    debug_dir,
                    record,
                    stdout_text=stdout_text,
                    stderr_text=stderr_text,
                    error={"returncode": None, "message": f"AGP subprocess timed out after {max_time}s"},
                )
                raise TimeoutError(f"AGP single-case subprocess timed out after {max_time}s")
            if returncode != 0:
                write_case_debug_artifacts(
                    debug_dir,
                    record,
                    stdout_text=stdout_text,
                    stderr_text=stderr_text,
                    error={"returncode": returncode, "message": "AGP subprocess failed"},
                )
                raise RuntimeError(
                    f"AGP single-case subprocess failed with code {returncode}\n"
                    f"stdout:\n{stdout_text[-4000:]}\n"
                    f"stderr:\n{stderr_text[-4000:]}"
                )
            payload = json.loads(result_path.read_text(encoding="utf-8"))
            payload_logs = payload.get("logs")
            if isinstance(payload_logs, str):
                stdout_text = f"{stdout_text}{payload_logs}"
            elif isinstance(payload_logs, dict):
                stdout_text = f"{stdout_text}{payload_logs.get('stdout', '')}"
                stderr_text = f"{stderr_text}{payload_logs.get('stderr', '')}"
            write_case_debug_artifacts(
                debug_dir,
                record,
                stdout_text=stdout_text,
                stderr_text=stderr_text,
                payload=payload,
            )

        raw_answer = payload.get("raw_answer")
        prediction = self._predict(record.dataset, raw_answer)
        correct = prediction_is_correct(record.dataset, prediction, record.target)
        if record.dataset == "hotpotqa":
            from shared_utils.eval.scoring import hotpot_scores
            payload.setdefault("metadata", {})["hotpotqa"] = hotpot_scores(prediction or "", record.target)
        return SingleCaseResult(
            repo=self.repo_name,
            dataset=record.dataset,
            index=record.index,
            input=record.input,
            target=record.target,
            raw_answer=raw_answer,
            prediction=prediction,
            correct=correct,
            metadata={
                **payload.get("metadata", {}),
                "mode": mode,
                "num_rounds": num_rounds,
                "resource_decision": resource_decision.asdict(),
            },
        )

    def _predict(self, dataset: str, raw_answer: Any) -> str | None:
        return extract_prediction(dataset, raw_answer)
