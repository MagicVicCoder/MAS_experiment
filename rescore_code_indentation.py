#!/usr/bin/env python3
"""Re-score saved HumanEval+ outputs after preserving code indentation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from shared_utils.eval.adapters.base import extract_prediction


def atomic_json(path: Path, value: object) -> None:
    temporary = path.with_name(path.name + ".indent-repair.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str))
    os.replace(temporary, path)


def atomic_text(path: Path, value: str) -> None:
    temporary = path.with_name(path.name + ".indent-repair.tmp")
    temporary.write_text(value)
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    run_dir = ROOT / "outputs/ready_runs" / args.run_id
    if not (run_dir / "plan.json").exists():
        parser.error("Run plan is missing")
    scorer = ROOT / "shared_utils/eval/scripts/score_code_ready.py"
    stamp = time.strftime("%Y%m%d-%H%M%S")
    repair_dir = run_dir / "repairs" / f"code_indentation_{stamp}"
    if repair_dir.exists():
        raise FileExistsError(repair_dir)
    staged = []
    with tempfile.TemporaryDirectory(prefix="code_indent_", dir=ROOT / "outputs/tmp") as scratch:
        scratch = Path(scratch)
        for metric_path in sorted(run_dir.glob("*/humaneval_plus/*/metrics.json")):
            row = json.loads(metric_path.read_text())
            if row.get("status") != "completed":
                continue
            dest = metric_path.parent
            response = json.loads((dest / "response.json").read_text())
            prediction = extract_prediction("humaneval_plus", response.get("raw_answer"))
            old_input = json.loads((dest / "code_score_input.json").read_text())
            if prediction == old_input["solution"]:
                continue
            work = scratch / row["method"] / str(row["index"])
            work.mkdir(parents=True)
            score_input = {"task_id": old_input["task_id"], "solution": prediction}
            atomic_json(work / "code_score_input.json", score_input)
            result = subprocess.run(
                [sys.executable, str(scorer), str(work)], cwd=ROOT,
                capture_output=True, text=True, timeout=610,
            )
            if result.returncode or not (work / "code_score.json").exists():
                raise RuntimeError(f"Scoring failed for {dest}: {result.stdout[-500:]} {result.stderr[-500:]}")
            score = json.loads((work / "code_score.json").read_text())
            updated = dict(row, prediction=prediction, correct=bool(score["correct"]), evalplus=score)
            staged.append((dest, row, updated, score_input, score))
            if len(staged) % 25 == 0:
                print(f"Scored {len(staged)} changed predictions", flush=True)

    repair_dir.mkdir(parents=True)
    for name in ("case_metrics.jsonl", "SCOREBOARD.csv"):
        source = run_dir / name
        if source.exists():
            shutil.copy2(source, repair_dir / name)
    changes = []
    for dest, old, updated, score_input, score in staged:
        backup = repair_dir / old["method"] / str(old["index"])
        backup.mkdir(parents=True)
        for name in ("metrics.json", "code_score_input.json", "code_score.json"):
            shutil.copy2(dest / name, backup / name)
        atomic_json(dest / "code_score_input.json", score_input)
        atomic_json(dest / "code_score.json", score)
        atomic_json(dest / "metrics.json", updated)
        changes.append({"method": old["method"], "index": old["index"],
                        "old_correct": old["correct"], "new_correct": updated["correct"]})

    if staged:
        rows = {}
        for path in run_dir.glob("*/*/*/metrics.json"):
            row = json.loads(path.read_text())
            rows[(row["method"], row["dataset"], row["index"])] = row
        case_path = run_dir / "case_metrics.jsonl"
        ordered = []
        for line in (repair_dir / "case_metrics.jsonl").read_text().splitlines():
            old = json.loads(line)
            ordered.append(rows[(old["method"], old["dataset"], old["index"])])
        atomic_text(case_path, "".join(json.dumps(row, ensure_ascii=False, default=str) + "\n" for row in ordered))
        plan = json.loads((run_dir / "plan.json").read_text())
        totals = []
        for item in plan:
            method, dataset = item["method"], item["dataset"]
            saved = [row for (m, d, _), row in rows.items() if m == method and d == dataset]
            planned = len(item["sample_ids"])
            totals.append({"method": method, "dataset": dataset, "planned": planned,
                           "saved": len(saved), "correct": sum(row.get("correct") is True for row in saved),
                           "accuracy": sum(row.get("correct") is True for row in saved) / planned if len(saved) == planned else None,
                           "failed": sum(row.get("status") == "error" for row in saved),
                           "hotpot_f1": sum(row.get("f1", 0) for row in saved) / planned
                           if dataset == "hotpotqa" and len(saved) == planned else None})
        score_path = run_dir / "SCOREBOARD.csv"
        temporary = score_path.with_name(score_path.name + ".indent-repair.tmp")
        with temporary.open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=totals[0]); writer.writeheader(); writer.writerows(totals)
        os.replace(temporary, score_path)

    audit = {"timestamp": stamp, "run_id": args.run_id,
             "extractor_sha256": hashlib.sha256((ROOT / "shared_utils/eval/adapters/base.py").read_bytes()).hexdigest(),
             "scorer_sha256": hashlib.sha256((ROOT / "shared_utils/eval/scripts/evalplus_worker.py").read_bytes()).hexdigest(),
             "rescored": len(staged), "changes": changes}
    atomic_json(repair_dir / "audit.json", audit)
    print(f"Reconciled {len(staged)} predictions; results in {run_dir}", flush=True)


if __name__ == "__main__":
    main()
