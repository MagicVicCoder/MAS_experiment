"""Audit the saved recovery results and build a separate consolidated view."""
import collections
import copy
import csv
import gzip
import hashlib
import json
import math
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/data/users/zjj/tracer/experiments")
sys.path.insert(0, str(ROOT))
from retry_failed_cases import plan_from_original
from shared_utils.eval.adapters.base import prediction_is_correct
from shared_utils.eval.scoring import hotpot_scores

SRC = ROOT / "outputs/ready_runs/six-baselines-v1"
FIX = ROOT / "outputs/ready_runs/failed-case-repair-20261003"
DYLAN = ROOT / "outputs/ready_runs/dylan-humaneval-repair-20261002"


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def key(row):
    return row["method"], row["dataset"], row["index"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_write(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


protected = [p / f for p in (SRC, DYLAN) for f in
             ("plan.json", "case_metrics.jsonl", "SCOREBOARD.csv", "provenance.json")]
before = {str(p): sha(p) for p in protected}
plan = json.loads((SRC / "plan.json").read_text())
repair_plan = json.loads((FIX / "plan.json").read_text())
assert repair_plan == plan_from_original(SRC), "Repair plan differs from source failures"
provenance = json.loads((FIX / "provenance.json").read_text())
assert provenance["source_plan_sha256"] == sha(SRC / "plan.json")
source = read_rows(SRC / "case_metrics.jsonl")
repairs = read_rows(FIX / "case_metrics.jsonl")
dylan = read_rows(DYLAN / "case_metrics.jsonl")
assert len(source) == 3600 and len(repairs) == 188 and len(dylan) == 100
for rows in (source, repairs, dylan):
    assert len({key(r) for r in rows}) == len(rows), "Duplicate result keys"
expected = {(g["method"], g["dataset"], s["index"]): s
            for g in plan for s in g["sample_ids"]}
assert set(expected) == {key(r) for r in source}
by_dataset = collections.defaultdict(list)
for g in plan:
    by_dataset[g["dataset"]].append(g["sample_ids"])
for ds, selections in by_dataset.items():
    assert all(s == selections[0] for s in selections), f"Sample IDs differ across methods: {ds}"
source_errors = {key(r) for r in source if r["status"] == "error"}
repair_keys = {key(r) for r in repairs}
dylan_keys = {key(r) for r in dylan}
assert repair_keys.isdisjoint(dylan_keys)
assert source_errors == repair_keys | dylan_keys and len(source_errors) == 288
assert all(k[:2] == ("dylan", "humaneval_plus") for k in dylan_keys)

scoring_checks = collections.Counter()
code_dataset = ROOT / "outputs/ready_20260915/data/HumanEvalPlus-v0.1.10.jsonl.gz"
with gzip.open(code_dataset, "rt") as code_input:
    problems = {p["task_id"]: p for p in (json.loads(line) for line in code_input if line.strip())}
for base, rows in ((FIX, repairs), (DYLAN, dylan)):
    for row in rows:
        k = key(row)
        folder = base / k[0] / k[1] / str(k[2])
        assert row["status"] == "completed", f"Unfinished: {k}"
        assert json.loads((folder / "metrics.json").read_text()) == row, f"Per-case metric mismatch: {k}"
        source_request = json.loads((SRC / k[0] / k[1] / str(k[2]) / "request.json").read_text())
        request = json.loads((folder / "request.json").read_text())
        assert request["record"] == source_request["record"], f"Frozen record changed: {k}"
        record = request["record"]
        assert record["index"] == k[2] and record["dataset"] == k[1]
        digest = hashlib.sha256(json.dumps(record["input"], sort_keys=True).encode()).hexdigest()
        assert digest == expected[k]["input_sha256"], f"Input hash mismatch: {k}"
        assert (folder / "command.json").is_file() and (folder / "llm_trace.jsonl").is_file()
        prediction = row.get("prediction")
        if k[1] == "humaneval_plus":
            score = json.loads((folder / "code_score.json").read_text())
            assert score == row["evalplus"], f"EvalPlus artifact mismatch: {k}"
            correct = score["base_status"] == "pass" and score["plus_status"] == "pass"
            assert score["correct"] is correct and row["correct"] is correct
            name = record["metadata"]["name"]
            match = re.fullmatch(r"HumanEval_(\d+)_(.+)", name)
            canonical = f"HumanEval/{match.group(1)}" if match else name
            assert score["task_id"] == canonical
            if match:
                assert problems[canonical]["entry_point"] == match.group(2)
            code_input = json.loads((folder / "code_score_input.json").read_text())
            assert code_input["task_id"] == name and code_input["solution"] == prediction
            scoring_checks["EvalPlus base and plus artifact checks"] += 1
        else:
            correct = (prediction_is_correct(k[1], prediction, record["target"])
                       if prediction is not None and str(prediction).strip() else False)
            assert bool(row["correct"]) == bool(correct), f"Score mismatch: {k}"
            if k[1] == "hotpotqa":
                scores = hotpot_scores(prediction or "", record["target"])
                assert all(math.isclose(row[n], value, abs_tol=1e-12) for n, value in scores.items())
            scoring_checks["Saved-answer scorer checks"] += 1

scoreboard = list(csv.DictReader((FIX / "SCOREBOARD.csv").open()))
assert len(scoreboard) == 4
for g in scoreboard:
    rows = [r for r in repairs if (r["method"], r["dataset"]) == (g["method"], g["dataset"])]
    assert int(g["planned"]) == len(rows) == int(g["saved"])
    assert int(g["correct"]) == sum(r["correct"] is True for r in rows)
    assert int(g["failed"]) == 0
    assert math.isclose(float(g["accuracy"]), sum(r["correct"] is True for r in rows) / len(rows))
    if g["dataset"] == "hotpotqa":
        assert math.isclose(float(g["hotpot_f1"]), sum(r["f1"] for r in rows) / len(rows))

replacements = {key(r): (FIX, r) for r in repairs}
replacements.update({key(r): (DYLAN, r) for r in dylan})
merged = []
filled_f1 = []
for row in source:
    k = key(row)
    base, selected = replacements.get(k, (SRC, row))
    result = copy.deepcopy(selected)
    result["result_source_run"] = str(base)
    if k[1] == "hotpotqa":
        request = json.loads((SRC / k[0] / k[1] / str(k[2]) / "request.json").read_text())
        scores = hotpot_scores(result.get("prediction") or "", request["record"]["target"])
        for name, value in scores.items():
            if name in result:
                assert math.isclose(result[name], value, abs_tol=1e-12), f"Hotpot {name} mismatch: {k}"
            else:
                result[name] = value
                if name == "f1":
                    filled_f1.append(k)
                    result["derived_scoring_note"] = "Missing original EM/F1 filled from the saved answer; empty answer scores zero."
    assert result["status"] == "completed"
    merged.append(result)
assert len(merged) == len({key(r) for r in merged}) == 3600

metrics = {"mmlu": "accuracy", "mmlu_pro": "accuracy", "gsm8k": "normalized_exact_match",
           "math500": "normalized_exact_match", "hotpotqa": "answer_token_f1",
           "humaneval_plus": "EvalPlus_pass@1"}
groups = []
for g in plan:
    rows = [r for r in merged if (r["method"], r["dataset"]) == (g["method"], g["dataset"])]
    assert len(rows) == len(g["sample_ids"]) == 100
    groups.append({"method": g["method"], "dataset": g["dataset"], "planned": 100,
                   "saved": len(rows), "correct": sum(r["correct"] is True for r in rows),
                   "failed": 0, "metric": metrics[g["dataset"]],
                   "score_percent": 100 * sum(r["f1"] if g["dataset"] == "hotpotqa" else float(r["correct"] is True)
                                              for r in rows) / len(rows)})
methods = []
for name in sorted({g["method"] for g in groups}):
    selected = [g for g in groups if g["method"] == name]
    assert len(selected) == 6
    methods.append({"method": name, "benchmarks": 6, "saved": 600, "failed": 0,
                    "mean_score_percent": sum(g["score_percent"] for g in selected) / 6})
(FIX / "merged_case_metrics.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in merged))
for filename, rows in (("MERGED_SCOREBOARD.csv", groups), ("MERGED_METHOD_SCORES.csv", methods)):
    with (FIX / filename).open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
after = {str(p): sha(p) for p in protected}
assert before == after, "Protected source artifacts changed"
audit = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "passed": True,
         "source_cases": 3600, "source_errors": 288, "repair_cases": 188, "independent_dylan_cases": 100,
         "merged_cases": 3600, "merged_failed": 0, "frozen_record_and_input_hash_checks": 288,
         "same_sample_ids_across_all_methods": True, "scoring_checks": dict(scoring_checks),
         "recovery_scoreboard_verified": True, "filled_missing_hotpot_f1_in_derived_view": filled_f1,
         "repair_parse_failures_counted_incorrect": [key(r) for r in repairs if r.get("parse_error")],
         "protected_source_hashes": after, "source_artifacts_unchanged_during_audit": True,
         "derived_artifact_hashes": {name: sha(FIX / name) for name in
             ("merged_case_metrics.jsonl", "MERGED_SCOREBOARD.csv", "MERGED_METHOD_SCORES.csv")},
         "serving_restart_provenance": str(FIX / "resume_provenance_20261010.json"),
         "evalplus_dataset_sha256": sha(code_dataset),
         "scorer_source_hashes": {str(p): sha(p) for p in
             (ROOT / "shared_utils/eval/adapters/base.py", ROOT / "shared_utils/eval/scoring.py",
              ROOT / "shared_utils/eval/scripts/evalplus_worker.py")}}
json_write(FIX / "completion_audit_20261011.json", audit)
print(json.dumps({"passed": True, "repair_cases": 188, "merged_cases": 3600, "failed": 0,
                  "scoring_checks": dict(scoring_checks), "filled_f1": filled_f1, "methods": methods}, indent=2))
