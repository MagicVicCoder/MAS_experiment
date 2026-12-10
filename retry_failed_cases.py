#!/usr/bin/env python3
"""Replay only failed frozen cases from a ready run, without changing it."""

from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from shared_utils.eval.adapters.base import extract_prediction, prediction_is_correct
from shared_utils.eval.run_logging import summarize_trace_rows
from shared_utils.eval.scoring import hotpot_scores

REPOS = {"moc": "MOC", "dylan": "DyLAN"}
GROUPS = (("moc", "mmlu"), ("moc", "math500"),
          ("moc", "humaneval_plus"), ("dylan", "hotpotqa"))


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".retry.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str))
    os.replace(temporary, path)


def check_service(protocol: dict) -> None:
    with urllib.request.urlopen("http://127.0.0.1:8003/v1/models", timeout=10) as response:
        data = json.load(response)
    model = next(item for item in data["data"] if item["id"] == protocol["model"])
    if protocol["snapshot"] not in model["root"] or model["max_model_len"] < 16384:
        raise RuntimeError("Qwen service snapshot/context mismatch")


def plan_from_original(source: Path) -> list[dict]:
    original_plan = json.loads((source / "plan.json").read_text())
    plan_map = {(item["method"], item["dataset"]): item for item in original_plan}
    errors = {}
    for line in (source / "case_metrics.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["status"] == "error":
            errors[(row["method"], row["dataset"], row["index"])] = row
    plan = []
    for method, dataset in GROUPS:
        original = plan_map[(method, dataset)]
        samples = [sample for sample in original["sample_ids"]
                   if (method, dataset, sample["index"]) in errors]
        plan.append({"method": method, "dataset": dataset, "samples": samples})
    if sum(len(item["samples"]) for item in plan) != 188:
        raise RuntimeError("Expected exactly 188 residual failed cases")
    return plan


def update_summary(dest: Path, plan: list[dict]) -> None:
    with (dest / ".summary.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _write_summary(dest, plan)


def _write_summary(dest: Path, plan: list[dict]) -> None:
    rows = {}
    for metric_path in dest.glob("*/*/*/metrics.json"):
        row = json.loads(metric_path.read_text())
        rows[(row["method"], row["dataset"], row["index"])] = row
    ordered = []
    totals = []
    for item in plan:
        method, dataset = item["method"], item["dataset"]
        selected = [rows[(method, dataset, sample["index"])]
                    for sample in item["samples"] if (method, dataset, sample["index"]) in rows]
        ordered.extend(selected)
        planned = len(item["samples"])
        totals.append({"method": method, "dataset": dataset, "planned": planned,
                       "saved": len(selected), "correct": sum(row.get("correct") is True for row in selected),
                       "accuracy": sum(row.get("correct") is True for row in selected) / planned
                       if planned and len(selected) == planned else None,
                       "failed": sum(row.get("status") == "error" for row in selected),
                       "hotpot_f1": sum(row.get("f1", 0) for row in selected) / planned
                       if dataset == "hotpotqa" and planned and len(selected) == planned else None})
    case_file = dest / "case_metrics.jsonl"
    case_temporary = case_file.with_name(case_file.name + ".retry.tmp")
    case_temporary.write_text("".join(json.dumps(row, ensure_ascii=False, default=str) + "\n" for row in ordered))
    os.replace(case_temporary, case_file)
    scoreboard = dest / "SCOREBOARD.csv"
    score_temporary = scoreboard.with_name(scoreboard.name + ".retry.tmp")
    with score_temporary.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=totals[0]); writer.writeheader(); writer.writerows(totals)
    os.replace(score_temporary, scoreboard)


def run_one(source: Path, dest: Path, protocol: dict, method: str, dataset: str,
            sample: dict, timeout_seconds: int, moc_node_timeout: int) -> None:
    index = sample["index"]
    original = source / method / dataset / str(index)
    request = json.loads((original / "request.json").read_text())
    original_request = dict(request)
    actual_sha = hashlib.sha256(json.dumps(request["record"]["input"], sort_keys=True).encode()).hexdigest()
    if request["record"]["index"] != index or actual_sha != sample["input_sha256"]:
        raise RuntimeError(f"Frozen sample mismatch: {method}/{dataset}/{index}")
    check_service(protocol)
    target = dest / method / dataset / str(index)
    if (target / "metrics.json").exists():
        return
    if target.exists():
        archive = dest / "attempts" / time.strftime("%Y%m%d-%H%M%S") / method / dataset / str(index)
        archive.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(target), str(archive))
    target.mkdir(parents=True)
    shutil.copy2(original / "request.json", target / "request.json")
    if method == "moc" and moc_node_timeout != int(request.get("max_time", 600)):
        request["max_time"] = moc_node_timeout
        write_json(target / "request_override.json", {
            "source_request": str(original / "request.json"),
            "original_max_time": original_request.get("max_time", 600),
            "repair_max_time": moc_node_timeout,
            "reason": "Increase per-node timeout for recovery after observed 600-second node timeouts.",
        })
        write_json(target / "request.json", request)
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               PYTHONPATH=str(ROOT), PYTHONHASHSEED="42", PYTHONDONTWRITEBYTECODE="1",
               SHARED_METHOD_CONFIG=str(source / "methods.json"),
               SHARED_LLM_TRACE_JSONL=str(target / "llm_trace.jsonl"),
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    for key in list(env):
        if key.endswith("_USE_MOCK_EMBEDDINGS"):
            env.pop(key)
    command = [str(ROOT / REPOS[method] / ".conda_env/bin/python"),
               str(ROOT / "shared_utils/eval/repo_entrypoints" / f"{method}_run_one.py"),
               "--input", str(target / "request.json"), "--output", str(target / "response.json"),
               "--repo-root", str(ROOT / REPOS[method]), "--experiments-root", str(ROOT)]
    write_json(target / "command.json", command)
    start = time.monotonic()
    with (target / "process.log").open("w") as log:
        result = subprocess.run(["timeout", "--kill-after=15s", f"{timeout_seconds}s", *command],
                                env=env, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        check_service(protocol)
        raise RuntimeError(f"{method}/{dataset}/{index} exited {result.returncode}; see {target / 'process.log'}")
    response = json.loads((target / "response.json").read_text())
    prediction = extract_prediction(dataset, response.get("raw_answer"))
    record = request["record"]
    row = {"method": method, "dataset": dataset, "index": index, "status": "completed",
           "prediction": prediction, "metadata": response.get("metadata"),
           "correct": (prediction_is_correct(dataset, prediction, record["target"])
                       if prediction is not None and str(prediction).strip() else False),
           "replay_source": str(original)}
    if prediction is None or not str(prediction).strip():
        row["parse_error"] = "Model response produced no extractable answer; counted incorrect in denominator."
    if method == "moc" and moc_node_timeout != int(original_request.get("max_time", 600)):
        row["execution_overrides"] = {"max_time": {"original": original_request.get("max_time", 600),
                                                    "repair": moc_node_timeout}}
    if dataset == "hotpotqa":
        row.update(hotpot_scores(prediction, record["target"]))
    if dataset == "humaneval_plus":
        write_json(target / "code_score_input.json",
                   {"task_id": record["metadata"]["name"], "solution": prediction})
        with (target / "scorer.log").open("w") as scorer_log:
            subprocess.run([sys.executable, str(ROOT / "shared_utils/eval/scripts/score_code_ready.py"),
                            str(target)], check=True, timeout=610,
                           stdout=scorer_log, stderr=subprocess.STDOUT)
        score = json.loads((target / "code_score.json").read_text())
        row.update(correct=bool(score["correct"]), evalplus=score)
    row["latency_seconds"] = time.monotonic() - start
    trace = target / "llm_trace.jsonl"
    traces = [json.loads(line) for line in trace.read_text().splitlines() if line.strip()] if trace.exists() else []
    row["usage"] = summarize_trace_rows(traces)
    if method == "moc":
        row["summary_usage"] = summarize_trace_rows(
            [item for item in traces if item.get("request_parameters", {}).get("temperature") == 0.1])
    metadata = row.get("metadata") or {}
    row["actual_agent_nums"] = len(metadata.get("agent_names") or metadata.get("agent_roles") or []) or 4
    write_json(target / "metrics.json", row)
    print("EVAL", method, dataset, index, row["status"], row["correct"],
          f"{row['latency_seconds']:.0f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-run", default="six-baselines-v1")
    parser.add_argument("--run-id", default="failed-case-repair-20261003")
    parser.add_argument("--group", choices=[f"{m}:{d}" for m, d in GROUPS] + ["all"], default="all")
    parser.add_argument("--limit", type=int, default=0, help="Maximum new cases in this invocation; 0 means all")
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--timeout-seconds", type=int, default=7200)
    parser.add_argument("--moc-node-timeout", type=int, default=1200)
    args = parser.parse_args()
    if args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
        parser.error("shard-index must be in [0, shard-count)")
    source = ROOT / "outputs/ready_runs" / args.source_run
    dest = ROOT / "outputs/ready_runs" / args.run_id
    plan = plan_from_original(source)
    dest.mkdir(parents=True, exist_ok=True)
    plan_file = dest / "plan.json"
    if plan_file.exists():
        if json.loads(plan_file.read_text()) != plan:
            raise RuntimeError("Repair plan changed")
    else:
        write_json(plan_file, plan)
        provenance = {"source_run": str(source), "source_plan_sha256": hashlib.sha256((source / "plan.json").read_bytes()).hexdigest(),
                      "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      "scorer_sha256": hashlib.sha256((ROOT / "shared_utils/eval/scripts/evalplus_worker.py").read_bytes()).hexdigest(),
                      "extractor_sha256": hashlib.sha256((ROOT / "shared_utils/eval/adapters/base.py").read_bytes()).hexdigest(),
                      "created": time.strftime("%Y-%m-%d %H:%M:%S %Z")}
        write_json(dest / "provenance.json", provenance)
    with (dest / "resume_events.jsonl").open("a") as events:
        events.write(json.dumps({"timestamp": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
                                 "argv": sys.argv,
                                 "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}) + "\n")
    protocol = json.loads((source / "methods.json").read_text())["protocol"]
    selected_groups = GROUPS if args.group == "all" else (tuple(args.group.split(":")),)
    count = 0
    for item in plan:
        method, dataset = item["method"], item["dataset"]
        if (method, dataset) not in selected_groups:
            continue
        for sample in item["samples"]:
            if sample["index"] % args.shard_count != args.shard_index:
                continue
            if (dest / method / dataset / str(sample["index"]) / "metrics.json").exists():
                continue
            if args.limit and count >= args.limit:
                update_summary(dest, plan)
                return
            run_one(source, dest, protocol, method, dataset, sample,
                    args.timeout_seconds, args.moc_node_timeout)
            count += 1
            update_summary(dest, plan)
    print(f"Completed {count} new cases; repair run {dest}", flush=True)


if __name__ == "__main__":
    main()
