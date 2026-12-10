"""Recover only this experiment's service and resume after a generation probe."""
import fcntl
import hashlib
import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path('/data/users/zjj/tracer/experiments')
HERE = ROOT / 'extra_baselines_20261015'
OUT = ROOT / 'outputs/additional_baselines_20261015'
SERVICE = ROOT / 'outputs/qwen_service/additional-baselines-20261015'
STATE = OUT / 'recovery_20261018.json'


def read(path):
    return json.loads(path.read_text())


def atomic(path, data):
    temp = path.with_name(path.name + '.tmp.' + str(os.getpid()))
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    temp.replace(path)


def live(pid, fragment=None):
    p = Path('/proc') / str(pid)
    try:
        return (p.joinpath('stat').read_text().split()[2] != 'Z' and
                (fragment is None or fragment in p.joinpath('cmdline').read_text().replace('\0', ' ')))
    except (FileNotFoundError, ProcessLookupError):
        return False


def healthy():
    try:
        data = json.loads(urllib.request.urlopen('http://127.0.0.1:8003/v1/models', timeout=3).read())
        return any(m['id'] == 'Qwen/Qwen2.5-32B-Instruct' for m in data['data'])
    except (OSError, ValueError, KeyError):
        return False


def main():
    lock = (OUT / 'recovery_20261018.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if STATE.exists():
        history = OUT / 'recovery_20261018_history'
        history.mkdir(exist_ok=True)
        atomic(history / f'{time.time_ns()}.json', read(STATE))
    state = {'pid': os.getpid(), 'started': time.time(), 'status': 'checking',
             'initial_completed': len(list((OUT / 'eval').glob('*/*/*/final.json')))}
    atomic(STATE, state)

    def update(**fields):
        state.update(**fields, updated=time.time())
        atomic(STATE, state)

    try:
        previous_job = read(OUT / 'job.json')
        if live(previous_job['pid'], str(HERE / 'pipeline.py')):
            update(status='existing_pipeline_live', pipeline_pid=previous_job['pid'])
            return
        provenance = read(OUT / 'provenance.json')
        assert hashlib.sha256((OUT / 'frozen_records.json').read_bytes()).hexdigest() == provenance['frozen_records_sha256']
        for name, digest in provenance['scorer_files'].items():
            assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
        original = read(OUT / 'eval/php/mmlu/0/attempt-001/request.json')
        for name in ('prompt_run_one.py', 'extra_runtime.py', 'safe_tools.py', 'run_suite.py'):
            assert hashlib.sha256((HERE / name).read_bytes()).hexdigest() == original['source_versions'][name], name
        mas_final = read(OUT / 'preflight/masrouter/mmlu/0/final.json')
        mas_request = read(Path(mas_final['attempt_directory']) / 'request.json')
        assert hashlib.sha256((HERE / 'masrouter_run_one.py').read_bytes()).hexdigest() == mas_request['source_versions']['masrouter_run_one.py']

        maintenance = (SERVICE / 'maintenance.lock').open('a')
        fcntl.flock(maintenance, fcntl.LOCK_EX | fcntl.LOCK_NB)
        receipt = read(SERVICE / 'receipt.json')
        ready = healthy()
        service_live = live(receipt['pid'], 'vllm.entrypoints.openai.api_server')
        if ready and not service_live:
            raise RuntimeError('Endpoint owner differs from the recorded own service; inspect before reuse')
        if not ready and not service_live:
            raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.total,memory.free,utilization.gpu',
                                           '--format=csv,noheader,nounits'], text=True)
            samples = [[int(x.strip()) for x in s.split(',')] for s in raw.splitlines()]
            memory = {s[0]: s[1:3] for s in samples}
            utilization = {s[0]: s[3] for s in samples}
            fraction, kv_bytes = 0.4, 2 * 1024**3
            eligible = [g for g in memory if g != 0 and memory[g][1] >= max(memory[g][0] * fraction + 1024, 22 * 1024)]
            update(status='capacity_check', observed_gpu_memory=memory, observed_utilization=utilization)
            if len(eligible) < 4:
                raise RuntimeError('Current free memory is insufficient; no other jobs will be stopped')
            gpus = sorted(eligible, key=lambda g: (utilization[g], -memory[g][1], g))[:4]
            update(selected_gpus=gpus)
            command = list(receipt['command'])
            command[command.index('--tensor-parallel-size') + 1] = '4'
            command[command.index('--gpu-memory-utilization') + 1] = str(fraction)
            if '--kv-cache-memory-bytes' in command:
                command[command.index('--kv-cache-memory-bytes') + 1] = str(kv_bytes)
            else:
                command += ['--kv-cache-memory-bytes', str(kv_bytes)]
            stamp = time.time_ns()
            atomic(SERVICE / f'receipt-before-recovery-{stamp}.json', receipt)
            logpath = SERVICE / f'vllm-recovery-{stamp}.log'
            env = os.environ.copy()
            env['CUDA_VISIBLE_DEVICES'] = ','.join(map(str, gpus))
            env['LD_LIBRARY_PATH'] = '/data/conda/envs/agentlab/lib' + (':' + env['LD_LIBRARY_PATH'] if env.get('LD_LIBRARY_PATH') else '')
            with logpath.open('a') as log:
                child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log,
                                         stderr=subprocess.STDOUT, start_new_session=True)
            old_pid = receipt['pid']
            receipt.update(pid=child.pid, command=command, gpu_ids=gpus, prelaunch_memory=memory,
                           previous_service_pid=old_pid, switched_at=time.time(), log=str(logpath),
                           kv_cache_memory_bytes_per_gpu=kv_bytes,
                           allocation_note='Recovery on available-capacity GPUs (see gpu_ids), excluding GPU0; explicit 2GiB KV per GPU; same BF16 Qwen snapshot and 16K context. Other jobs untouched; latency observational.')
            atomic(SERVICE / 'receipt.json', receipt)
            with (SERVICE / 'restarts.jsonl').open('a') as f:
                f.write(json.dumps({'time': time.time(), 'old_pid': old_pid, 'new_pid': child.pid,
                                    'command': command, 'gpu_ids': gpus, 'memory': memory,
                                    'log': str(logpath), 'reason': 'Explicit KV cache recovery after failed profiling-based startup'}) + '\n')
        update(status='waiting_service', service_pid=receipt['pid'], service_log=receipt.get('log'))
        for _ in range(90):
            if healthy():
                break
            if not live(receipt['pid'], 'vllm.entrypoints.openai.api_server'):
                raise RuntimeError('Own service exited during startup; inspect retained service log')
            update(status='waiting_service')
            time.sleep(10)
        else:
            update(status='startup_still_pending', service_process_live=live(receipt['pid']))
            return

        update(status='generation_probe')
        payload = {'model': 'Qwen/Qwen2.5-32B-Instruct', 'messages': [{'role': 'user', 'content': 'Reply with READY.'}],
                   'temperature': 0, 'top_p': 1, 'max_tokens': 8, 'seed': 42}
        request = urllib.request.Request('http://127.0.0.1:8003/v1/chat/completions',
                                         data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(request, timeout=60) as response:
            probe = json.loads(response.read())
        if not probe.get('choices') or not probe['choices'][0]['message'].get('content', '').strip():
            raise RuntimeError('Generation health probe returned no text')
        atomic(SERVICE / f'generation-probe-{time.time_ns()}.json',
               {'time': time.time(), 'purpose': 'service health only; excluded from experiment records',
                'request': payload, 'response': probe})
        atomic(OUT / f'job-before-recovery-{time.time_ns()}.json', previous_job)
        python = str(ROOT / 'DyLAN/.conda_env/bin/python')
        result = subprocess.run([python, str(HERE / 'launch_pipeline.py')], cwd=ROOT,
                                check=True, capture_output=True, text=True, timeout=45)
        update(status='pipeline_launched', launch_output=result.stdout.strip(),
               generation_probe_ok=True, final_count_before_resume=len(list((OUT / 'eval').glob('*/*/*/final.json'))))
    except Exception as exc:
        update(status='needs_attention', error_type=type(exc).__name__, error=str(exc))
        raise


if __name__ == '__main__':
    main()
