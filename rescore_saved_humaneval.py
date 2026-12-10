#!/usr/bin/env python3
"""Score saved HumanEval+ predictions and reconcile metrics after the runner exits."""
import argparse
import csv
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def log(message):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), message, flush=True)


def write_atomic(path, content):
    temp = path.with_name(path.name + ".repair.tmp")
    temp.write_text(content)
    os.replace(temp, path)


def score_missing(run_dir):
    scorer = ROOT / "shared_utils/eval/scripts/score_code_ready.py"
    python = ROOT / "DyLAN/.conda_env/bin/python"
    count = 0
    failures = 0
    for metric_path in sorted(run_dir.glob("*/humaneval_plus/*/metrics.json")):
        row = json.loads(metric_path.read_text())
        if "evalplus" in row or not row.get("error") or "score_code_ready.py" not in row["error"]:
            continue
        dest = metric_path.parent
        if (dest / "code_score.json").exists():
            continue
        if not (dest / "code_score_input.json").exists():
            failures += 1
            log(f"Missing score input: {dest}")
            continue
        result = subprocess.run([str(python), str(scorer), str(dest)], cwd=ROOT,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        write_atomic(dest / "rescore.log", result.stdout)
        if result.returncode or not (dest / "code_score.json").exists():
            failures += 1
            log(f"Rescore failed: {dest} exit={result.returncode}")
        else:
            count += 1
            if count % 10 == 0:
                log(f"Scored {count} saved predictions")
    return count, failures


def runner_alive(pid):
    try:
        command = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ")
    except FileNotFoundError:
        return False
    return b"run_ready.py resume" in command


def finalize(run_dir):
    repair_dir = run_dir / "repairs"
    repair_dir.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    changed = []
    for metric_path in sorted(run_dir.glob("*/humaneval_plus/*/metrics.json")):
        row = json.loads(metric_path.read_text())
        score_path = metric_path.parent / "code_score.json"
        if "evalplus" in row or not row.get("error") or "score_code_ready.py" not in row["error"]:
            continue
        if not score_path.exists():
            row["status"] = "error"
            write_atomic(metric_path, json.dumps(row, indent=2, ensure_ascii=False))
            changed.append({"method": row["method"], "index": row["index"], "result": "unscored"})
            continue
        score = json.loads(score_path.read_text())
        row.update(correct=bool(score["correct"]), evalplus=score, status="completed")
        row.pop("error", None)
        write_atomic(metric_path, json.dumps(row, indent=2, ensure_ascii=False))
        changed.append({"method": row["method"], "index": row["index"], "result": score})

    rows = {}
    for path in run_dir.glob("*/*/*/metrics.json"):
        row = json.loads(path.read_text())
        rows[(row["method"], row["dataset"], row["index"])] = row
    case_file = run_dir / "case_metrics.jsonl"
    if case_file.exists():
        backup = repair_dir / f"case_metrics.before_humaneval_rescore.{stamp}.jsonl"
        backup.write_bytes(case_file.read_bytes())
        seen = set()
        repaired_lines = []
        for line in backup.read_text().splitlines():
            old = json.loads(line)
            key = (old["method"], old["dataset"], old["index"])
            if key in rows and key not in seen:
                repaired_lines.append(json.dumps(rows[key], ensure_ascii=False, default=str))
                seen.add(key)
        for key in sorted(rows.keys() - seen):
            repaired_lines.append(json.dumps(rows[key], ensure_ascii=False, default=str))
        write_atomic(case_file, "\n".join(repaired_lines) + "\n")

    plan = json.loads((run_dir / "plan.json").read_text())
    totals = []
    for item in plan:
        method, dataset = item["method"], item["dataset"]
        planned = len(item["sample_ids"])
        saved = [x for (m, d, _), x in rows.items() if m == method and d == dataset]
        totals.append({"method": method, "dataset": dataset, "planned": planned,
                       "saved": len(saved), "correct": sum(x.get("correct") is True for x in saved),
                       "accuracy": sum(x.get("correct") is True for x in saved) / planned if len(saved) == planned else None,
                       "failed": sum(x.get("status") == "error" for x in saved),
                       "hotpot_f1": sum(x.get("f1", 0) for x in saved) / planned
                                    if dataset == "hotpotqa" and len(saved) == planned else None})
    scoreboard = run_dir / "SCOREBOARD.csv"
    if scoreboard.exists():
        (repair_dir / f"SCOREBOARD.before_humaneval_rescore.{stamp}.csv").write_bytes(scoreboard.read_bytes())
    temp = scoreboard.with_name(scoreboard.name + ".repair.tmp")
    with temp.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=totals[0]); writer.writeheader(); writer.writerows(totals)
    os.replace(temp, scoreboard)
    audit = {"timestamp": stamp, "scorer_sha256": hashlib.sha256(
        (ROOT / "shared_utils/eval/scripts/evalplus_worker.py").read_bytes()).hexdigest(),
        "changed": changed, "saved_metrics": len(rows)}
    write_atomic(repair_dir / f"humaneval_rescore.{stamp}.json", json.dumps(audit, indent=2, ensure_ascii=False))
    log(f"Reconciled {len(changed)} HumanEval+ rows; saved metrics={len(rows)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--watch-pid", type=int)
    args = parser.parse_args()
    run_dir = ROOT / "outputs/ready_runs" / args.run_id
    if not (run_dir / "plan.json").exists():
        parser.error("Run plan missing")
    scored, failed = score_missing(run_dir)
    log(f"Initial rescore complete: scored={scored}, failed={failed}")
    if args.watch_pid:
        while runner_alive(args.watch_pid):
            time.sleep(120)
        log("Runner ended; scoring any remaining saved failures")
        score_missing(run_dir)
    finalize(run_dir)


if __name__ == "__main__":
    main()
