#!/usr/bin/env python3
"""Wait for enough unoccupied GPU memory, then restore Qwen and resume one run."""
import argparse
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL_URL = "http://127.0.0.1:8003/v1/models"


def log(message):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), message, flush=True)


def model_state(protocol):
    try:
        with urllib.request.urlopen(MODEL_URL, timeout=5) as response:
            health = json.load(response)
    except (OSError, ValueError, urllib.error.URLError):
        return "absent"
    for model in health.get("data", []):
        if model.get("id") == protocol["model"]:
            if protocol["snapshot"] in model.get("root", "") and model.get("max_model_len", 0) >= 16384:
                return "ready"
    return "mismatch"


def available_gpus():
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.total,memory.free", "--format=csv,noheader,nounits"],
        text=True,
    )
    candidates = []
    for line in output.splitlines():
        index, total, free = [part.strip() for part in line.split(",")]
        total, free = int(total), int(free)
        if free >= total * 0.5 + 1024:
            candidates.append((index, free))
    return [index for index, _ in sorted(candidates, key=lambda item: (-item[1], int(item[0])))[:4]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--poll-seconds", type=int, default=120)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    run_dir = ROOT / "outputs" / "ready_runs" / args.run_id
    if not (run_dir / "plan.json").is_file():
        parser.error(f"Run plan not found: {run_dir}")
    protocol = json.loads((run_dir / "methods.json").read_text())["protocol"]
    last_status = None
    while True:
        state = model_state(protocol)
        if state == "mismatch":
            log("Port 8003 serves a different model; stopping without changing it")
            return 1
        if state == "ready":
            if args.once:
                log("Matching Qwen service is ready")
                return 0
            break
        gpus = available_gpus()
        status = f"waiting: {len(gpus)}/4 GPUs have at least 50% free memory; candidates={gpus}"
        if status != last_status:
            log(status)
            last_status = status
        if args.once:
            return 0
        if len(gpus) < 4:
            time.sleep(args.poll_seconds)
            continue
        log(f"Starting pinned Qwen on GPUs {','.join(gpus)}")
        result = subprocess.run(
            [sys.executable, str(ROOT / "serve_qwen.py"), "--gpus", ",".join(gpus)],
            cwd=ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        log(result.stdout.strip())
        if result.returncode:
            log("Launch guard rejected the GPU allocation; waiting for another free window")
            time.sleep(args.poll_seconds)
            continue
        for _ in range(90):
            state = model_state(protocol)
            if state == "ready":
                break
            if state == "mismatch":
                log("A different model appeared on port 8003; stopping")
                return 1
            time.sleep(10)
        if state != "ready":
            log("Qwen did not become ready within 15 minutes; inspect its latest vllm.log")
            return 1
        break
    log("Verified matching Qwen service; resuming saved experiment")
    result = subprocess.run(
        [str(ROOT / "DyLAN/.conda_env/bin/python"), str(ROOT / "run_ready.py"), "resume", "--run-id", args.run_id],
        cwd=ROOT,
    )
    log(f"Runner exited with code {result.returncode}")
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
