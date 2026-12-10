"""Resource planning for repository subprocesses.

The eval controller keeps repositories as black boxes, but each repository may
need a small local model before it calls the shared LLM service. This module
chooses subprocess environment variables from repo-specific resource profiles.
"""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


PROFILES_DIR = Path(__file__).resolve().parent / "profiles"


@dataclass
class ResourceDecision:
    repo: str
    policy: str
    selected_gpu: int | None = None
    cuda_visible_devices: str | None = None
    reason: str = ""
    profile: dict[str, Any] = field(default_factory=dict)
    candidates: list[dict[str, Any]] = field(default_factory=list)
    env_updates: dict[str, str] = field(default_factory=dict)

    def asdict(self) -> dict[str, Any]:
        return {
            "repo": self.repo,
            "policy": self.policy,
            "selected_gpu": self.selected_gpu,
            "cuda_visible_devices": self.cuda_visible_devices,
            "reason": self.reason,
            "profile": self.profile,
            "candidates": self.candidates,
            "env_updates": self.env_updates,
        }


def build_repo_env(
    repo: str,
    *,
    base_env: dict[str, str] | None = None,
    policy: str = "auto",
) -> tuple[dict[str, str], ResourceDecision]:
    """Return environment for a repo subprocess plus the resource decision.

    Policies:
    - auto: choose a GPU only when CUDA_VISIBLE_DEVICES was not set by caller.
    - force-auto: choose a GPU even if CUDA_VISIBLE_DEVICES already exists.
    - cpu: force CUDA_VISIBLE_DEVICES="".
    - none: do not change resource env vars.
    """

    env = dict(base_env or os.environ)
    profile = _load_profile(repo)
    decision = ResourceDecision(repo=repo, policy=policy, profile=profile)

    if policy == "none":
        decision.cuda_visible_devices = env.get("CUDA_VISIBLE_DEVICES")
        decision.reason = "resource planning disabled"
        return env, decision

    if policy == "cpu":
        decision.env_updates.update(_apply_profile_env(env, profile))
        env["CUDA_VISIBLE_DEVICES"] = ""
        decision.cuda_visible_devices = ""
        decision.reason = "forced CPU mode"
        return env, decision

    if policy not in {"auto", "force-auto"}:
        raise ValueError(f"Unsupported GPU policy {policy!r}")

    decision.env_updates.update(_apply_profile_env(env, profile))

    current_visible = env.get("CUDA_VISIBLE_DEVICES")
    if policy == "auto" and current_visible is not None:
        decision.cuda_visible_devices = current_visible
        decision.reason = "caller already set CUDA_VISIBLE_DEVICES"
        return env, decision

    requirement = _cuda_requirement(profile)
    if not requirement:
        decision.cuda_visible_devices = env.get("CUDA_VISIBLE_DEVICES")
        decision.reason = "repo profile has no CUDA requirement"
        return env, decision

    gpus = _query_gpus()
    decision.candidates = gpus
    selected = _select_gpu(gpus, requirement)
    if selected is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(selected["index"])
        decision.selected_gpu = int(selected["index"])
        decision.cuda_visible_devices = str(selected["index"])
        decision.reason = (
            f"selected GPU {selected['index']} with {selected['memory_free_mb']} MB free "
            f"for {requirement['name']}"
        )
        return env, decision

    if requirement.get("allow_cpu_fallback", True):
        env["CUDA_VISIBLE_DEVICES"] = ""
        decision.cuda_visible_devices = ""
        decision.reason = (
            f"no GPU satisfies {requirement['name']} min_free_mb="
            f"{requirement['min_free_mb']}; falling back to CPU"
        )
        return env, decision

    raise RuntimeError(
        f"No GPU satisfies {repo} resource requirement {requirement['name']} "
        f"min_free_mb={requirement['min_free_mb']}"
    )


def _load_profile(repo: str) -> dict[str, Any]:
    path = PROFILES_DIR / f"{repo.lower()}.json"
    if not path.exists():
        return {"repo": repo.lower(), "cuda_requirements": []}
    return json.loads(path.read_text(encoding="utf-8"))


def _apply_profile_env(env: dict[str, str], profile: dict[str, Any]) -> dict[str, str]:
    updates: dict[str, str] = {}
    for item in profile.get("environment", []):
        name = str(item["name"])
        value = str(item["value"])
        if item.get("path_must_exist") and not Path(value).exists():
            continue
        env.setdefault(name, value)
        updates[name] = env[name]
    return updates


def _cuda_requirement(profile: dict[str, Any]) -> dict[str, Any] | None:
    requirements = profile.get("cuda_requirements") or []
    if not requirements:
        return None
    return max(requirements, key=lambda item: int(item.get("min_free_mb", 0)))


def _query_gpus() -> list[dict[str, Any]]:
    command = [
        "nvidia-smi",
        "--query-gpu=index,name,memory.total,memory.used,memory.free",
        "--format=csv,noheader,nounits",
    ]
    try:
        completed = subprocess.run(
            command,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return []

    gpus: list[dict[str, Any]] = []
    for line in completed.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 5:
            continue
        index, name, total, used, free = parts
        gpus.append(
            {
                "index": int(index),
                "name": name,
                "memory_total_mb": int(total),
                "memory_used_mb": int(used),
                "memory_free_mb": int(free),
            }
        )
    return gpus


def _select_gpu(gpus: list[dict[str, Any]], requirement: dict[str, Any]) -> dict[str, Any] | None:
    min_free_mb = int(requirement.get("min_free_mb", 0))
    excluded = {int(item) for item in requirement.get("exclude_gpu_ids", [])}
    avoided = {int(item) for item in requirement.get("avoid_gpu_ids", [])}

    eligible = [
        gpu
        for gpu in gpus
        if int(gpu["index"]) not in excluded and int(gpu["memory_free_mb"]) >= min_free_mb
    ]
    if not eligible:
        return None

    preferred = [gpu for gpu in eligible if int(gpu["index"]) not in avoided]
    candidates = preferred or eligible
    return max(candidates, key=lambda gpu: int(gpu["memory_free_mb"]))
