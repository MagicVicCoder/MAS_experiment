#!/usr/bin/env python3
"""Persist a saved model response whose answer parser returned no answer."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from shared_utils.eval.adapters.base import extract_prediction, prediction_is_correct
from shared_utils.eval.run_logging import summarize_trace_rows
from retry_failed_cases import plan_from_original, update_summary


def atomic_json(path: Path, value: object) -> None:
    temporary = path.with_name(path.name + ".parse-repair.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str))
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--source-run", default="six-baselines-v1")
    parser.add_argument("--method", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--index", required=True, type=int)
    args = parser.parse_args()
    run_dir = ROOT / "outputs/ready_runs" / args.run_id
    target = run_dir / args.method / args.dataset / str(args.index)
    request = json.loads((target / "request.json").read_text())
    response = json.loads((target / "response.json").read_text())
    prediction = extract_prediction(args.dataset, response.get("raw_answer"))
    record = request["record"]
    row = {"method": args.method, "dataset": args.dataset, "index": args.index,
           "status": "completed", "prediction": prediction,
           "correct": (prediction_is_correct(args.dataset, prediction, record["target"])
                       if prediction is not None and str(prediction).strip() else False),
           "metadata": response.get("metadata"), "replay_source": str(target),
           "parse_error": "Model response produced no extractable answer; counted incorrect in denominator."}
    trace = target / "llm_trace.jsonl"
    traces = [json.loads(line) for line in trace.read_text().splitlines() if line.strip()] if trace.exists() else []
    row["usage"] = summarize_trace_rows(traces)
    if args.method == "moc":
        row["summary_usage"] = summarize_trace_rows(
            [item for item in traces if item.get("request_parameters", {}).get("temperature") == 0.1])
    metadata = row.get("metadata") or {}
    row["actual_agent_nums"] = len(metadata.get("agent_names") or metadata.get("agent_roles") or []) or 4
    start = (target / "request.json").stat().st_mtime
    end = (target / "response.json").stat().st_mtime
    row["latency_seconds"] = max(0, end - start)
    atomic_json(target / "metrics.json", row)
    plan = plan_from_original(ROOT / "outputs/ready_runs" / args.source_run)
    update_summary(run_dir, plan)
    print(json.dumps({"status": row["status"], "correct": row["correct"],
                      "prediction": repr(prediction), "latency_seconds": row["latency_seconds"]}))


if __name__ == "__main__":
    main()
