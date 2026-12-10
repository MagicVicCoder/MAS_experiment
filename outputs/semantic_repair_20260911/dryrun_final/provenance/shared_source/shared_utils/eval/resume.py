"""Resume and stop-condition helpers for long-running evaluation suites."""

from __future__ import annotations

from typing import Any, Iterable


COMPLETED_CASE_STATUSES = frozenset({"success", "wrong", "unscored"})
RECORDED_CASE_STATUSES = frozenset({*COMPLETED_CASE_STATUSES, "error"})

_QUOTA_MARKERS = (
    "insufficient_quota",
    "exceeded your current quota",
    "current quota, please check your plan and billing",
    "billing quota",
    "run out of credits",
    "ran out of credits",
    "no balance left",
    "insufficient balance",
    "insufficient credits",
    "credit balance is too low",
    "no quota for key",
)


class QuotaExhaustedPause(RuntimeError):
    """Signal that a suite must pause without completing the current case."""

    def __init__(self, message: str, *, row: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.row = row


def is_quota_exhaustion_error(error: BaseException | str) -> bool:
    """Identify credit/quota exhaustion without treating ordinary 429s as fatal."""
    text = _error_text(error).lower()
    return any(marker in text for marker in _QUOTA_MARKERS)


def metric_key(row: dict[str, Any]) -> tuple[str, str, int] | None:
    try:
        return str(row["repo"]), str(row["dataset"]), int(row["index"])
    except (KeyError, TypeError, ValueError):
        return None


def latest_case_metrics(rows: Iterable[dict[str, Any]]) -> dict[tuple[str, str, int], dict[str, Any]]:
    """Return the last durable metric row for each repo/dataset/index key."""
    latest: dict[tuple[str, str, int], dict[str, Any]] = {}
    for row in rows:
        key = metric_key(row)
        if key is not None:
            latest[key] = row
    return latest


def plan_case_metrics(
    rows: Iterable[dict[str, Any]],
    *,
    repo: str,
    dataset: str,
    indexes: Iterable[int],
) -> list[dict[str, Any]]:
    latest = latest_case_metrics(rows)
    return [
        latest[(repo, dataset, int(index))]
        for index in indexes
        if (repo, dataset, int(index)) in latest
    ]


def should_skip_recorded_case(metric: dict[str, Any] | None, *, retry_errors: bool) -> bool:
    if not metric:
        return False
    status = str(metric.get("status") or "")
    if status in COMPLETED_CASE_STATUSES:
        return True
    return status == "error" and not retry_errors


def _error_text(error: BaseException | str) -> str:
    if not isinstance(error, BaseException):
        return str(error)
    parts: list[str] = []
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        parts.append(f"{type(current).__name__}: {current}")
        current = current.__cause__ or current.__context__
    return "\n".join(parts)
