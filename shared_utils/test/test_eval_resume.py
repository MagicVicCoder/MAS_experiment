from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from shared_utils.eval.adapters.base import SingleCaseResult
from shared_utils.eval.datasets import EvalRecord
from shared_utils.eval.resume import QuotaExhaustedPause, is_quota_exhaustion_error
from shared_utils.eval.run_logging import append_jsonl, read_jsonl, repair_jsonl_tail
from shared_utils.eval.scripts import run_full_eval


class _FakeAdapter:
    def __init__(self, *, quota_indexes: set[int] | None = None) -> None:
        self.quota_indexes = quota_indexes or set()
        self.calls: list[int] = []

    async def run_single_case(self, record: EvalRecord, **_: object) -> SingleCaseResult:
        self.calls.append(record.index)
        if record.index in self.quota_indexes:
            raise RuntimeError(
                "chat completions failed with HTTP 429: "
                "{'code': 'insufficient_quota', 'key': 'sk-proj-SECRET123456789'}"
            )
        return SingleCaseResult(
            repo="agentprune",
            dataset=record.dataset,
            index=record.index,
            input=record.input,
            target=record.target,
            raw_answer="18",
            prediction="18",
            correct=True,
            metadata={"input_tokens": 10, "output_tokens": 2, "llm_calls": 1},
        )


def _args(*, retry_errors: bool = False) -> argparse.Namespace:
    return argparse.Namespace(
        run_type="smoke",
        llm_config="shared_utils/llm_configs/mock_llm.json",
        agent_nums=1,
        num_rounds=1,
        mode="DirectAnswer",
        max_time=30,
        gpu_policy="cpu",
        output_jsonl=None,
        fail_fast=False,
        retry_errors=retry_errors,
    )


class EvalResumeTests(unittest.IsolatedAsyncioTestCase):
    def test_preflight_failure_threshold_status(self) -> None:
        self.assertEqual(
            run_full_eval._preflight_summary_status(
                failures=0,
                quota_pauses=0,
                max_failures=2,
            ),
            "passed",
        )
        self.assertEqual(
            run_full_eval._preflight_summary_status(
                failures=2,
                quota_pauses=0,
                max_failures=2,
            ),
            "passed_with_failures",
        )
        self.assertEqual(
            run_full_eval._preflight_summary_status(
                failures=3,
                quota_pauses=0,
                max_failures=2,
            ),
            "failed",
        )
        self.assertEqual(
            run_full_eval._preflight_summary_status(
                failures=0,
                quota_pauses=1,
                max_failures=2,
            ),
            "paused_quota",
        )

    async def test_quota_pause_keeps_current_case_pending_then_resumes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            suite_dir = Path(directory) / "suite"
            records = [
                EvalRecord(dataset="gsm8k", index=0, input={"question": "q0"}, target="18"),
                EvalRecord(dataset="gsm8k", index=1, input={"question": "q1"}, target="18"),
            ]
            plan = run_full_eval.RunPlan(
                suite_id="suite",
                run_id="suite_agentprune_gsm8k",
                repo="agentprune",
                dataset="gsm8k",
                repo_root=Path(directory) / "AgentPrune",
                available_records=2,
                total_cases=2,
                records=records,
            )

            first_adapter = _FakeAdapter(quota_indexes={1})
            with mock.patch.object(run_full_eval, "get_adapter", return_value=first_adapter):
                with self.assertRaises(QuotaExhaustedPause):
                    await run_full_eval._run_plan(
                        plan=plan,
                        args=_args(),
                        model_alias="mock_llm",
                        progress=run_full_eval.Progress(2, mode="none"),
                        suite_dir=suite_dir,
                    )

            combo_dir = suite_dir / "agentprune" / "gsm8k"
            metrics = read_jsonl(combo_dir / "case_metrics.jsonl")
            self.assertEqual([row["index"] for row in metrics], [0])
            self.assertTrue((combo_dir / "cases" / "000000.json").is_file())
            checkpoint = json.loads((combo_dir / "checkpoint.json").read_text(encoding="utf-8"))
            self.assertEqual(checkpoint["status"], "paused_quota")
            self.assertEqual(checkpoint["next_pending_index"], 1)
            pause_text = (combo_dir / "pause_events.jsonl").read_text(encoding="utf-8")
            self.assertNotIn("sk-proj-SECRET", pause_text)
            self.assertIn("[REDACTED_OPENAI_KEY]", pause_text)

            second_adapter = _FakeAdapter()
            with mock.patch.object(run_full_eval, "get_adapter", return_value=second_adapter):
                row = await run_full_eval._run_plan(
                    plan=plan,
                    args=_args(),
                    model_alias="mock_llm",
                    progress=run_full_eval.Progress(1, mode="none"),
                    suite_dir=suite_dir,
                )

            self.assertEqual(second_adapter.calls, [1])
            self.assertEqual(row["completed_cases"], 2)
            latest = read_jsonl(combo_dir / "case_metrics.jsonl")
            self.assertEqual([item["index"] for item in latest], [0, 1])
            checkpoint = json.loads((combo_dir / "checkpoint.json").read_text(encoding="utf-8"))
            self.assertEqual(checkpoint["status"], "completed")
            self.assertEqual(checkpoint["remaining_cases"], 0)

    def test_quota_classifier_does_not_confuse_rate_limit(self) -> None:
        self.assertTrue(is_quota_exhaustion_error("429 insufficient_quota"))
        self.assertTrue(is_quota_exhaustion_error("You exceeded your current quota"))
        self.assertFalse(is_quota_exhaustion_error("429 rate_limit_exceeded; retry after 2 seconds"))

    def test_jsonl_reader_ignores_only_truncated_final_line(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "metrics.jsonl"
            path.write_text('{"index": 0}\n{"index":', encoding="utf-8")
            self.assertEqual(read_jsonl(path), [{"index": 0}])
            self.assertTrue(repair_jsonl_tail(path))
            append_jsonl(path, {"index": 1})
            self.assertEqual(read_jsonl(path), [{"index": 0}, {"index": 1}])

    def test_jsonl_repair_rejects_middle_corruption(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "metrics.jsonl"
            path.write_text('{"index": 0}\nnot-json\n{"index": 1}\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                repair_jsonl_tail(path)


if __name__ == "__main__":
    unittest.main()
