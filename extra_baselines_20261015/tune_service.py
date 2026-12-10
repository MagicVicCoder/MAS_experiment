"""One-time preflight maintenance of this experiment's own processes only."""
import json
import os
import signal
import subprocess
import time
from pathlib import Path

from extra_runtime import atomic, append

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / 'outputs/additional_baselines_20261015'
SERVICE = ROOT / 'outputs/qwen_service/additional-baselines-20261015'
receipt = json.loads((SERVICE / 'receipt.json').read_text())
if '--tensor-parallel-size' not in receipt['command']:
    raise RuntimeError('Unrecognized service receipt')
if receipt['command'][receipt['command'].index('--tensor-parallel-size') + 1] == '2':
    print('ALREADY_TP2')
    raise SystemExit(0)
if list((OUT / 'eval').glob('*/*/*/final.json')):
    raise RuntimeError('Service tuning is restricted to preflight, before formal evaluation')
state_path = OUT / 'job.json'
state = json.loads(state_path.read_text())
if state.get('stage') != 'waiting_for_initial_preflight':
    raise RuntimeError('Unexpected active pipeline stage')

def owned(pid, marker):
    try:
        command = Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0', b' ').decode()
    except FileNotFoundError:
        return False
    if marker not in command:
        raise RuntimeError(f'PID {pid} does not match this experiment')
    if os.getpgid(pid) != pid:
        raise RuntimeError('Unexpected process group')
    return True

pipeline_pid, runner_pid = state['pid'], state['wait_pid']
if owned(pipeline_pid, str(HERE / 'pipeline.py')):
    os.killpg(pipeline_pid, signal.SIGTERM)
if owned(runner_pid, str(HERE / 'run_suite.py')):
    os.killpg(runner_pid, signal.SIGTERM)
state.update(status='maintenance', maintenance_reason='Restore official 100-word argument constraint; reduce SYS-linked tensor-parallel communication',
             maintenance_time=time.time())
atomic(state_path, state)
event = {'phase': 'preflight', 'reason': state['maintenance_reason'], 'time': time.time(),
         'old_runner_pid': runner_pid, 'old_pipeline_pid': pipeline_pid,
         'preserved_attempts': [str(path) for path in (OUT / 'preflight').glob('*/*/*/attempt-*')]}
append(OUT / 'maintenance_events.jsonl', event)
atomic(SERVICE / f'receipt-before-tp2-{time.time_ns()}.json', receipt)
if owned(receipt['pid'], 'vllm.entrypoints.openai.api_server'):
    os.killpg(receipt['pid'], signal.SIGTERM)
for _ in range(60):
    processes = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits'], text=True)
    # The service workers can have their own process groups; wait for memory release.
    output = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.total,memory.free', '--format=csv,noheader,nounits'], text=True)
    memory = {int(line.split(',')[0]): [int(x.strip()) for x in line.split(',')[1:]] for line in output.splitlines()}
    if all(memory[g][1] >= memory[g][0] * 0.75 + 1024 for g in [0, 3]):
        break
    time.sleep(2)
else:
    raise RuntimeError('Insufficient free memory after stopping own service; no other job was touched')
command = receipt['command'].copy()
command[command.index('--tensor-parallel-size') + 1] = '2'
command[command.index('--gpu-memory-utilization') + 1] = '0.75'
env = os.environ.copy()
env.update(CUDA_VISIBLE_DEVICES='0,3', LD_LIBRARY_PATH='/data/conda/envs/agentlab/lib')
with (SERVICE / 'vllm.log').open('a') as log:
    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env,
                               cwd=ROOT, start_new_session=True)
updated = {**receipt, 'pid': process.pid, 'command': command, 'gpu_ids': [0, 3], 'prelaunch_memory': memory,
           'allocation_note': 'Preflight-only switch to TP2 on GPUs 0 and 3. Same BF16 snapshot, 16K context, max_num_seqs=1. Other jobs untouched.',
           'previous_service_pid': receipt['pid'], 'switched_at': time.time()}
atomic(SERVICE / 'receipt.json', updated)
atomic(OUT / 'service_tp2_launch.json', updated)
print(json.dumps({'new_pid': process.pid, 'gpu_ids': [0, 3], 'tensor_parallel': 2, 'receipt': str(SERVICE / 'receipt.json')}), flush=True)
