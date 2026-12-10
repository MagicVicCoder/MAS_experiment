"""Detached single-worker pipeline with persistent recovery and no duplicate scoring."""
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from extra_runtime import atomic, append

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / 'outputs/additional_baselines_20261015'


def health():
    from run_suite import service_health
    try:
        service_health()
        return True
    except Exception:
        return False


def ensure_service():
    if health():
        return
    receipt_path = ROOT / 'outputs/qwen_service/additional-baselines-20261015/receipt.json'
    receipt = json.loads(receipt_path.read_text())
    try:
        os.kill(receipt['pid'], 0)
        alive = True
    except ProcessLookupError:
        alive = False
    if not alive:
        output = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.total,memory.free',
                                          '--format=csv,noheader,nounits'], text=True)
        memory = {int(line.split(',')[0]): [int(v.strip()) for v in line.split(',')[1:]]
                  for line in output.splitlines()}
        fraction = float(receipt['command'][receipt['command'].index('--gpu-memory-utilization') + 1])
        if any(memory[g][1] < memory[g][0] * fraction + 1024 for g in receipt['gpu_ids']):
            raise RuntimeError('Own Qwen service stopped and GPU capacity is insufficient to restart safely')
        env = os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES=','.join(map(str, receipt['gpu_ids'])),
                   LD_LIBRARY_PATH='/data/conda/envs/agentlab/lib' + (':' + env['LD_LIBRARY_PATH'] if env.get('LD_LIBRARY_PATH') else ''))
        with (receipt_path.parent / 'vllm.log').open('a') as log:
            process = subprocess.Popen(receipt['command'], stdout=log, stderr=subprocess.STDOUT,
                                       env=env, cwd=ROOT, start_new_session=True)
        event = {'old_pid': receipt['pid'], 'new_pid': process.pid, 'time': time.time(),
                 'command': receipt['command'], 'gpu_ids': receipt['gpu_ids'], 'memory': memory}
        append(receipt_path.parent / 'restarts.jsonl', event)
        receipt['pid'] = process.pid
        atomic(receipt_path, receipt)
    for _ in range(90):
        if health():
            return
        time.sleep(10)
    raise RuntimeError('Qwen service failed to become healthy')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT / 'pipeline.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status = {'pid': os.getpid(), 'started': time.time(), 'status': 'running', 'stages': []}
    atomic(OUT / 'job.json', status)
    # A manually started preflight may still be finishing; let its current case complete.
    prior = int(os.environ.get('EXTRA_WAIT_PID', '0'))
    if prior:
        status.update(stage='waiting_for_initial_preflight', wait_pid=prior)
        atomic(OUT / 'job.json', status)
        while Path(f'/proc/{prior}').exists():
            time.sleep(10)
    python = str(ROOT / 'DyLAN/.conda_env/bin/python')
    stages = [('preflight_php_debate', ['preflight', '--methods', 'php', 'llm_debate']),
              ('train_masrouter', ['train', '--methods', 'masrouter']),
              ('preflight_masrouter', ['preflight', '--methods', 'masrouter']),
              ('evaluate_all', ['run']), ('final_audit', ['audit'])]
    try:
        for name, arguments in stages:
            success = False
            for attempt in range(1, 6):
                ensure_service()
                status.update(stage=name, stage_attempt=attempt, last_update=time.time())
                atomic(OUT / 'job.json', status)
                path = OUT / f'pipeline-{name}-{time.time_ns()}.log'
                print('STAGE_BEGIN', name, attempt, path, flush=True)
                with path.open('w') as log:
                    result = subprocess.run([python, str(HERE / 'run_suite.py'), *arguments],
                                            stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
                event = {'stage': name, 'attempt': attempt, 'exit_code': result.returncode,
                         'log': str(path), 'time': time.time()}
                status['stages'].append(event)
                append(OUT / 'pipeline_events.jsonl', event)
                atomic(OUT / 'job.json', status)
                if result.returncode == 0:
                    success = True
                    break
                # Completed wrong answers are already final and are never rerun.
                time.sleep(30)
            if not success:
                raise RuntimeError(f'Stage {name} failed repeatedly; evidence preserved for investigation')
        status.update(status='completed', completed=time.time())
    except Exception as exc:
        status.update(status='needs_attention', error=str(exc), last_update=time.time())
        raise
    finally:
        atomic(OUT / 'job.json', status)


if __name__ == '__main__':
    main()
