"""Keep this experiment queued/running without stopping other server jobs.

Model, prompts, frozen questions, checkpoints, and scorers are never changed.
The existing recovery helper owns model startup, its probe, and pipeline resumption.
"""
import fcntl
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path('/data/users/zjj/tracer/experiments')
HERE = ROOT / 'extra_baselines_20261015'
OUT = ROOT / 'outputs/additional_baselines_20261015'
SERVICE = ROOT / 'outputs/qwen_service/additional-baselines-20261015'
STATE = OUT / 'persistent_supervisor.json'


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def live(pid, fragment):
    if not pid:
        return False
    p = Path('/proc') / str(pid)
    try:
        return (p.joinpath('stat').read_text().split()[2] != 'Z' and
                fragment in p.joinpath('cmdline').read_text().replace('\0', ' '))
    except (FileNotFoundError, ProcessLookupError):
        return False


def healthy():
    try:
        data = json.loads(urllib.request.urlopen('http://127.0.0.1:8003/v1/models', timeout=3).read())
        return any(m['id'] == 'Qwen/Qwen2.5-32B-Instruct' for m in data['data'])
    except (OSError, ValueError, KeyError):
        return False


def atomic(path, data):
    temp = path.with_name(path.name + '.tmp.' + str(os.getpid()))
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    temp.replace(path)


def main():
    lock = (OUT / 'persistent_supervisor.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    previous = read(STATE)
    attempts = previous.get('recent_recovery_times', [])
    state = {'pid': os.getpid(), 'started': time.time(), 'status': 'checking'}
    prior_event = None

    def update(status, **fields):
        nonlocal prior_event
        if status not in {'needs_attention', 'inspection_retry'}:
            state.pop('error', None)
            state.pop('error_type', None)
        state.update(status=status, updated=time.time(), recent_recovery_times=attempts, **fields)
        atomic(STATE, state)
        event = (status, state.get('completed'), state.get('pipeline_pid'), state.get('service_pid'))
        if event != prior_event:
            with (OUT / 'supervisor_events.jsonl').open('a') as f:
                f.write(json.dumps(state, ensure_ascii=False) + '\n')
            prior_event = event

    while True:
        try:
            count = len(list((OUT / 'eval').glob('*/*/*/final.json')))
            job, audit = read(OUT / 'job.json'), read(OUT / 'audit.json')
            if job.get('status') == 'completed':
                if count == 1800 and audit.get('all_complete') and not audit.get('errors'):
                    update('experiment_data_ready', completed=count)
                else:
                    update('needs_attention', completed=count, error='Completed job lacks complete audit')
                return
            if live(job.get('pid'), str(HERE / 'pipeline.py')):
                update('evaluating', completed=count, pipeline_pid=job['pid'], stage=job.get('stage'))
                time.sleep(60)
                continue
            process_list = subprocess.check_output(['ps', '-eo', 'pid,args'], text=True)
            formal = [int(line.strip().split(None, 1)[0]) for line in process_list.splitlines()
                      if str(HERE / 'run_suite.py') + ' run' in line]
            if formal:
                update('existing_evaluator_running', completed=count, evaluator_pids=formal)
                time.sleep(60)
                continue
            recovery = read(OUT / 'recovery_20261018.json')
            if live(recovery.get('pid'), str(HERE / 'recover_service_20261018.py')):
                update('existing_recovery_running', completed=count, recovery_pid=recovery['pid'])
                time.sleep(60)
                continue
            receipt = read(SERVICE / 'receipt.json')
            service_live = live(receipt.get('pid'), 'vllm.entrypoints.openai.api_server')
            responding = healthy()
            if responding and not service_live:
                update('needs_attention', completed=count, error='Endpoint owner differs from recorded own service')
                return
            if service_live and not responding:
                update('waiting_existing_service', completed=count, service_pid=receipt['pid'])
                time.sleep(60)
                continue
            if not service_live:
                raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.total,memory.free,utilization.gpu',
                                               '--format=csv,noheader,nounits'], text=True)
                samples = [[int(x.strip()) for x in line.split(',')] for line in raw.splitlines()]
                eligible = [s[0] for s in samples if s[0] != 0 and s[2] >= max(s[1] * 0.4 + 1024, 22 * 1024)]
                if len(eligible) < 4:
                    update('waiting_gpu_capacity', completed=count, eligible_gpus=eligible,
                           gpu_samples=samples, required_gpu_count=4,
                           note='GPU0 excluded; no other jobs are stopped; same BF16 model and 16K context retained')
                    time.sleep(60)
                    continue
            attempts[:] = [t for t in attempts if t > time.time() - 3600]
            if len(attempts) >= 3:
                update('needs_attention', completed=count, error='Three recovery launches within one hour; inspect repeated failures')
                return
            with (OUT / 'supervisor_recovery_attempts.log').open('a') as log:
                child = subprocess.Popen([sys.executable, str(HERE / 'recover_service_20261018.py')],
                                         cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            attempts.append(time.time())
            while child.poll() is None:
                update('recovering_service', completed=count, recovery_pid=child.pid)
                time.sleep(10)
            result = read(OUT / 'recovery_20261018.json')
            if result.get('error_type') in {'AssertionError', 'KeyError'}:
                update('needs_attention', completed=count, error=result.get('error'), recovery=result)
                return
            if result.get('status') == 'needs_attention' and 'free memory is insufficient' in result.get('error', ''):
                attempts.pop()  # Capacity changed before launch; no model was started.
            update('recovery_check_finished', completed=count, recovery_status=result.get('status'),
                   recovery_error=result.get('error'), recovery_exit_code=child.returncode)
            time.sleep(60)
        except Exception as exc:
            update('inspection_retry', error_type=type(exc).__name__, error=str(exc))
            time.sleep(60)


if __name__ == '__main__':
    main()
