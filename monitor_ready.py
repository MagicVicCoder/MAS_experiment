#!/usr/bin/env python3
"""Read-only live monitor for run_ready.py; never sends signals to experiment processes."""
from pathlib import Path
import argparse,json,os,subprocess,time,urllib.request,datetime,sys

def read_json(p,default=None):
    try:
        if hasattr(p,'read'):return json.load(p)
        return json.loads(Path(p).read_text())
    except Exception:return default
def lines(p):
    try:return [x for x in Path(p).read_text(errors='replace').splitlines() if x.strip()]
    except Exception:return []
def gpu_status():
    try:
        out=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,memory.total,utilization.gpu,temperature.gpu','--format=csv,noheader,nounits'],text=True,timeout=5)
        return '; '.join('GPU '+','.join(x.strip() for x in r.split(',')) for r in out.splitlines())
    except Exception as e:return 'GPU_UNAVAILABLE '+str(e)
def process_status(run_id):
    try:out=subprocess.check_output(['ps','-u',str(os.getuid()),'-o','pid=,etime=,pcpu=,args='],text=True)
    except Exception:return []
    return [r.strip() for r in out.splitlines() if run_id in r and ('run_ready.py run' in r or 'repo_entrypoints' in r)]
def health():
    try:
        d=read_json(urllib.request.urlopen('http://127.0.0.1:8003/v1/models',timeout=3),{})
        model=d.get('data',[{}])[0];return 'QWEN_OK '+str(model.get('id'))+' ctx='+str(model.get('max_model_len'))
    except Exception as e:return 'QWEN_ERROR '+str(e)
def inspect(run):
    plan=read_json(run/'plan.json',[]) or []; planned=sum(len(x.get('sample_ids',[])) for x in plan)
    metrics=[];traces=[];logs=[];completed=[]
    for p in run.rglob('metrics.json'):
        d=read_json(p,{}) or {};metrics.append(d);completed.append(str(p))
    for p in run.rglob('llm_trace.jsonl'):
        for s in lines(p):
            try:traces.append(json.loads(s))
            except Exception: logs.append((str(p),'malformed trace JSON'))
    for p in run.rglob('process.log'):
        tail='\n'.join(lines(p)[-80:])
        for token in ('Traceback','CUDA out of memory','OutOfMemoryError','Connection refused','timeout','Timeout','HTTP 5'):
            if token in tail:logs.append((str(p),token))
    errors=[]
    for m in metrics:
        if m.get('status')=='error' or m.get('error'):errors.append(f"{m.get('method')}/{m.get('dataset')}[{m.get('index')}] {m.get('error','status=error')}")
        if m.get('status')=='completed' and (m.get('prediction') is None or not str(m.get('prediction')).strip()):errors.append(f"{m.get('method')}/{m.get('dataset')}[{m.get('index')}] empty prediction")
    trace_errors=[str(x.get('error')) for x in traces if x.get('error')]
    errors.extend('LLM: '+x for x in trace_errors[-20:])
    outputs=[str(m.get('prediction')).strip() for m in metrics if m.get('prediction')]
    repeated=[]
    if len(outputs)>=5:
        from collections import Counter
        value,n=Counter(outputs).most_common(1)[0]
        if n/len(outputs)>=.8:repeated=[f'repeated prediction {n}/{len(outputs)}: {value[:100]}']
    return {'planned':planned,'completed':len(metrics),'errors':errors,'logs':logs,'traces':len(traces),'trace_errors':len(trace_errors),'repeated':repeated,'plan_rows':plan}
def render(run,run_id):
 x=inspect(run);pct=100*x['completed']/x['planned'] if x['planned'] else 0
 print('\033[2J\033[H',end='');print('run_ready monitor (read-only)  '+datetime.datetime.now().astimezone().isoformat(timespec='seconds'));print('Run:',run_id);print(f"Progress: {x['completed']}/{x['planned']} ({pct:.2f}%) | trace rows: {x['traces']} | trace errors: {x['trace_errors']}")
 print('Process:', 'ACTIVE' if process_status(run_id) else 'NO run_ready process found');print('Service:',health());print(gpu_status());
 for p in x['plan_rows']:
  got=sum(1 for m in run.glob(f"{p['method']}/{p['dataset']}/*/metrics.json"));print(f"  {p['method']:12} {p['dataset']:16} {got:4}/{len(p.get('sample_ids',[]))}")
 if x['errors'] or x['logs'] or x['repeated']:
  print('\nALERTS:')
  for e in (x['errors'][-12:]+[f'{p}: {e}' for p,e in x['logs'][-8:]]+x['repeated']):print('  !',e[:240])
 else:print('\nAlerts: none detected')
 print('\nCtrl-C exits monitor only; experiment processes are untouched.')
def main():
 p=argparse.ArgumentParser();p.add_argument('--run-id',required=True);p.add_argument('--run-root',default='outputs/ready_runs');p.add_argument('--interval',type=int,default=10);p.add_argument('--once',action='store_true');a=p.parse_args();run=Path(a.run_root)/a.run_id
 if not (run/'plan.json').is_file():raise SystemExit('Run not found or plan.json missing: '+str(run))
 while True:
  render(run,a.run_id)
  if a.once:break
  try:time.sleep(max(2,a.interval))
  except KeyboardInterrupt:print('\nMonitor exited; active run was not stopped.');break
if __name__=='__main__':main()
