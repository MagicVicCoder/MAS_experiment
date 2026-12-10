"""Adapter registry."""

from __future__ import annotations

from pathlib import Path

from shared_utils.eval.adapters.base import RepoAdapter


def get_adapter(repo: str, *, repo_root: str | Path) -> RepoAdapter:
    repo = repo.lower()
    if repo == "agp":
        from shared_utils.eval.adapters.agp import AGPAdapter

        return AGPAdapter(repo_root=repo_root)
    if repo == "agentprune":
        from shared_utils.eval.adapters.agentprune import AgentPruneAdapter

        return AgentPruneAdapter(repo_root=repo_root)
    if repo == "gdesigner":
        from shared_utils.eval.adapters.gdesigner import GDesignerAdapter

        return GDesignerAdapter(repo_root=repo_root)
    if repo == "dylan":
        from shared_utils.eval.adapters.dylan import DyLANAdapter

        return DyLANAdapter(repo_root=repo_root)
    if repo == "dala":
        from shared_utils.eval.adapters.dala import DALAAdapter

        return DALAAdapter(repo_root=repo_root)
    if repo == "moc":
        from shared_utils.eval.adapters.moc import MOCAdapter

        return MOCAdapter(repo_root=repo_root)
    raise ValueError(f"Unsupported repo adapter {repo!r}")
