"""Launch and register the persistent experiment process on the server."""
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / 'outputs/additional_baselines_20261015'
state = OUT / 'job.json'
if state.exists():
    old = json.loads(state.read_text())
    process_path = Path('/proc/' + str(old['pid']))
    try:
        own_live_pipeline = (process_path.joinpath('stat').read_text().split()[2] != 'Z' and
                             str(HERE / 'pipeline.py') in process_path.joinpath('cmdline').read_text().replace('\0', ' '))
    except (FileNotFoundError, ProcessLookupError):
        own_live_pipeline = False
    if own_live_pipeline:
        print(json.dumps({'already_running': old}))
        raise SystemExit(0)
processes = subprocess.check_output(['ps', '-eo', 'pid,args'], text=True)
prior = []
for line in processes.splitlines():
    if str(HERE / 'run_suite.py') + ' preflight --methods php llm_debate' in line:
        prior.append(int(line.strip().split(None, 1)[0]))
env = os.environ.copy()
if prior:
    env['EXTRA_WAIT_PID'] = str(prior[0])
with (OUT / 'pipeline.log').open('a') as log:
    process = subprocess.Popen([sys.executable, str(HERE / 'pipeline.py')],
                               stdout=log, stderr=subprocess.STDOUT, env=env,
                               cwd=HERE.parent, start_new_session=True)
print(json.dumps({'pipeline_pid': process.pid, 'waiting_for_preflight_pid': prior,
                  'status': str(state), 'output': str(OUT)}))
