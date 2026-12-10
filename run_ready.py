#!/usr/bin/env python3
"""Isolated repo processes, fixed shared test IDs, explicit controller training."""
from pathlib import Path
import argparse,dataclasses,json,os,subprocess,sys,time,hashlib,csv,urllib.request,shutil
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R))
from shared_utils.eval.datasets import load_eval_records,SUPPORTED_DATASETS
from shared_utils.eval.adapters.base import extract_prediction,prediction_is_correct
REPOS={'agp':'AGP','moc':'MOC','agentprune':'AgentPrune','gdesigner':'GDesigner','dala':'Cost-Effective-Communication','dylan':'DyLAN'}
class ServiceUnavailable(RuntimeError):pass
def write(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2,ensure_ascii=False,default=str))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def service_health(cfg):
 try:
  health=json.load(urllib.request.urlopen('http://127.0.0.1:8003/v1/models',timeout=10))
  model=next(x for x in health['data'] if x['id']==cfg['protocol']['model'])
  if cfg['protocol']['snapshot'] not in model['root'] or model['max_model_len']<16384:
   raise ValueError('Service snapshot/context mismatch')
  return health
 except Exception as exc:raise ServiceUnavailable(f'Qwen service unavailable or mismatched: {exc}') from exc
def main():
 p=argparse.ArgumentParser();p.add_argument('action',choices=['doctor','dry-run','train','eval','run','resume','resume-check']);p.add_argument('--methods',nargs='+',choices=list(REPOS),default=list(REPOS));p.add_argument('--datasets',nargs='+',choices=SUPPORTED_DATASETS,default=list(SUPPORTED_DATASETS));p.add_argument('--limit',type=int,default=100);p.add_argument('--iterations',type=int,default=10);p.add_argument('--batch-size',type=int,default=4);p.add_argument('--run-id',default=time.strftime('%Y%m%d-%H%M%S'));p.add_argument('--controller-dir',default='outputs/controllers/ready');a=p.parse_args()
 if min(a.limit,a.iterations,a.batch_size)<1:p.error('counts must be positive')
 os.chdir(R);llm=R/'shared_utils/llm_configs/qwen32b_semantic_v1.json'
 out=R/'outputs/ready_runs'/a.run_id;resuming=a.action in {'resume','resume-check'}
 if resuming:
  if not (out/'plan.json').is_file():raise FileNotFoundError('Cannot resume: plan.json missing in '+str(out))
  methodpath=out/'methods.json';frozenllm=out/'llm.json'
  cfg=json.loads(methodpath.read_text());provenance=json.loads((out/'provenance.json').read_text())
  saved_plan=json.loads((out/'plan.json').read_text());plans=[]
  for item in saved_plan:
   all_records={r.index:r for r in load_eval_records(item['dataset'],repo_root=R/'AGP')}
   records=[]
   for expected in item['sample_ids']:
    record=all_records[expected['index']]
    actual=hashlib.sha256(json.dumps(record.input,sort_keys=True).encode()).hexdigest()
    if actual!=expected['input_sha256']:raise ValueError(f"Dataset drift for {item['dataset']} index {record.index}")
    records.append(record)
   plans.append((item['method'],item['dataset'],records,Path(item['checkpoint']) if item.get('checkpoint') else None))
  stamp=time.strftime('%Y%m%d-%H%M%S')
  with (out/'resume_events.jsonl').open('a') as f:f.write(json.dumps({'timestamp':stamp,'argv':sys.argv,'runner_sha256':sha(Path(__file__)),'saved_metrics':len(list(out.glob('*/*/*/metrics.json')))})+'\n')
 else:
  cfg=json.loads((R/'shared_utils/eval/configs/semantic_v1.json').read_text())
  if out.exists():raise FileExistsError('Choose a new --run-id; existing evidence is immutable')
  out.mkdir(parents=True)
 if not resuming:
  for m in ['agentprune','gdesigner','dala']:
   cfg['methods'][m].update(checkpoint=str(R/a.controller_dir/m/'{dataset}.pt'),num_iterations=a.iterations,batch_size=a.batch_size)
   if m=='agentprune':cfg['methods'][m]['imp_per_iterations']=min(5,a.iterations)
  summary_path=out/'summary_llm.json';write(summary_path,json.loads((R/cfg['methods']['moc']['summary_config']).read_text()))
  cfg['methods']['moc']['summary_config']=str(summary_path)
  methodpath=out/'methods.json';write(methodpath,cfg)
  frozenllm=out/'llm.json';write(frozenllm,json.loads(llm.read_text()))
  provenance={'command':sys.argv,'protocol':cfg['protocol'],'files':{},'repos':{},'datasets':{}}
  for m,name in REPOS.items():
   repo=R/name
   provenance['repos'][m]={'commit':subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()}
   diff=subprocess.check_output(['git','-C',str(repo),'diff','HEAD'],text=True);(out/(m+'.diff')).write_text(diff)
  for base in ['shared_utils',*REPOS.values()]:
   for directory,dirs,files in os.walk(R/base):
    dirs[:]=[x for x in dirs if x not in {'.conda_env','.git','__pycache__','node_modules','outputs','.venv'}]
    for name in files:
     if name.endswith(('.py','.sh','.yaml','.yml')):
      f=Path(directory)/name;provenance['files'][str(f.relative_to(R))]=sha(f)
  for f in [Path(__file__),R/'serve_qwen.py',R/'shared_utils/llm_configs/qwen32b_moc_summary.json']:
   provenance['files'][str(f.relative_to(R))]=sha(f)
  plans=[]
  for d in a.datasets:
   records=load_eval_records(d,repo_root=R/'AGP')[:a.limit]
   provenance['datasets'][d]=[{'index':r.index,'id':r.metadata.get('name') or r.metadata.get('id') or r.metadata.get('question_id') or str(r.index),'input_sha256':hashlib.sha256(json.dumps(r.input,sort_keys=True).encode()).hexdigest()} for r in records]
   for m in a.methods:
    opts=dict(cfg['methods'][m]);opts.update(opts.pop('datasets',{}).get(d,{}))
    cp=opts.get('checkpoint');cp=Path(cp.format(dataset=d)) if cp else None
    if cp and not cp.is_absolute():cp=R/cp
    manifest=R/opts['training_manifest'] if opts.get('training_manifest') else None
    if manifest and not manifest.is_file():raise FileNotFoundError(manifest)
    if manifest:provenance['files'][str(manifest.relative_to(R))]=sha(manifest)
    plans.append((m,d,records,cp))
  write(out/'provenance.json',provenance)
  write(out/'plan.json',[{'method':m,'dataset':d,'sample_ids':provenance['datasets'][d],'checkpoint':str(cp) if cp else None,'needs_training':m in ['agentprune','gdesigner','dala'] and not cp.exists()} for m,d,rs,cp in plans])
 if a.action=='dry-run':print(out);return
 if a.action=='resume-check':
  preserved=len(list(out.glob('*/*/*/metrics.json')))
  planned=sum(len(records) for _,_,records,_ in plans)
  print(f'RESUME_CHECK_OK planned={planned} preserved={preserved} remaining={planned-preserved}')
  return
 health=service_health(cfg)
 write(out/('resume_service_'+stamp+'.json' if resuming else 'service.json'),health)
 if a.action=='doctor':
  for m in a.methods:
   if not (R/REPOS[m]/'.conda_env/bin/python').is_file():raise FileNotFoundError('Missing repo environment: '+m)
  for m,d,_,cp in plans:
   if cp and not cp.exists():print('TRAINING_REQUIRED',m,d,cp)
  print('Service and dataset prerequisites checked; missing controllers are trained by action run. See',out);return
 env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONPATH=str(R),PYTHONHASHSEED='42',PYTHONDONTWRITEBYTECODE='1',SHARED_METHOD_CONFIG=str(methodpath),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
 for key in list(env):
  if key.endswith('_USE_MOCK_EMBEDDINGS'):env.pop(key)
 metrics=[]
 if resuming:
  for saved in out.glob('*/*/*/metrics.json'):
   metrics.append(json.loads(saved.read_text()))
  print(f'RESUME {a.run_id}: preserving {len(metrics)} completed/error cases',flush=True)
 def archive_partial(dest):
  if not dest.exists() or (dest/'metrics.json').exists():return
  archive=out/'resume_attempts'/stamp/dest.relative_to(out);archive.parent.mkdir(parents=True,exist_ok=True)
  shutil.move(str(dest),str(archive));print('ARCHIVED_PARTIAL',dest.relative_to(out),'->',archive.relative_to(out),flush=True)
 def call(m,d,record,phase,dest):
  service_health(cfg)
  dest.mkdir(parents=True,exist_ok=True)
  request={'record':dataclasses.asdict(record),'phase':phase,'agent_nums':4,'num_rounds':3,'mode':'MethodDefault','seed':42,'max_time':600,'llm_config':str(frozenllm),'method_config':str(methodpath)}
  write(dest/'request.json',request);env['SHARED_LLM_TRACE_JSONL']=str(dest/'llm_trace.jsonl')
  command=[str(R/REPOS[m]/'.conda_env/bin/python'),str(R/'shared_utils/eval/repo_entrypoints'/f'{m}_run_one.py'),'--input',str(dest/'request.json'),'--output',str(dest/'response.json'),'--repo-root',str(R/REPOS[m]),'--experiments-root',str(R)]
  write(dest/'command.json',command)
  with (dest/'process.log').open('w') as log:
   try:subprocess.run(['timeout','--kill-after=15s',str(7200*a.iterations if phase=='train' else 3600)+'s',*command],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
   except subprocess.CalledProcessError:
    service_health(cfg)
    raise
  return json.loads((dest/'response.json').read_text())
 for m,d,records,cp in plans:
  if m in ['agentprune','gdesigner','dala'] and a.action in ['train','run','resume'] and not cp.exists():
   training_dest=out/m/d/'training';archive_partial(training_dest)
   print('TRAIN',m,d,flush=True);call(m,d,records[0],'train',training_dest)
  if a.action=='train':continue
  if cp and not cp.exists():raise FileNotFoundError(f'{cp}: use action run or train first')
  if cp:provenance['files'][str(cp)]=sha(cp);write(out/'provenance.json',provenance)
  for record in records:
   dest=out/m/d/str(record.index)
   if resuming and (dest/'metrics.json').is_file():continue
   archive_partial(dest);start=time.monotonic();row={'method':m,'dataset':d,'index':record.index,'correct':False,'status':'error'}
   try:
    result=call(m,d,record,'eval',dest);pred=extract_prediction(d,result.get('raw_answer'));row.update(prediction=pred,metadata=result.get('metadata'),status='completed',correct=prediction_is_correct(d,pred,record.target))
    if pred is None or not str(pred).strip():raise ValueError('Answer parse failure: empty or unrecognized prediction')
    if d=='hotpotqa':
     from shared_utils.eval.scoring import hotpot_scores
     row.update(hotpot_scores(pred or '',record.target))
    if d=='humaneval_plus':
     write(dest/'code_score_input.json',{'task_id':record.metadata['name'],'solution':pred or ''})
     subprocess.run([sys.executable,str(R/'shared_utils/eval/scripts/score_code_ready.py'),str(dest)],check=True,stdout=(dest/'scorer.log').open('w'),stderr=subprocess.STDOUT)
     score=json.loads((dest/'code_score.json').read_text());row.update(correct=score['correct'],evalplus=score)
   except ServiceUnavailable as exc:
    print(f'PAUSED_SERVICE {m} {d} {record.index}: {exc}',flush=True)
    raise SystemExit(75) from exc
   except Exception as exc:row.update(error=str(exc),correct=False)
   row['latency_seconds']=time.monotonic()-start
   trace=dest/'llm_trace.jsonl';traces=[json.loads(l) for l in trace.read_text().splitlines() if l.strip()] if trace.exists() else []
   from shared_utils.eval.run_logging import summarize_trace_rows
   row['usage']=summarize_trace_rows(traces)
   if m=='moc':
    summary=[x for x in traces if x.get('request_parameters',{}).get('temperature')==0.1]
    row['summary_usage']=summarize_trace_rows(summary)
   meta=row.get('metadata') or {};row['actual_agent_nums']=len(meta.get('agent_names') or meta.get('agent_roles') or []) or 4
   metrics.append(row);write(dest/'metrics.json',row)
   with (out/'case_metrics.jsonl').open('a') as f:f.write(json.dumps(row,default=str)+'\n')
   print('EVAL',m,d,record.index,row['status'],row['correct'],flush=True)
  totals=[]
  for mm,dd,rr,_ in plans:
   done=[x for x in metrics if x['method']==mm and x['dataset']==dd]
   totals.append({'method':mm,'dataset':dd,'planned':len(rr),'saved':len(done),'correct':sum(x['correct'] is True for x in done),'accuracy':sum(x['correct'] is True for x in done)/len(rr) if len(done)==len(rr) else None,'failed':sum(x['status']=='error' for x in done),'hotpot_f1':sum(x.get('f1',0) for x in done)/len(rr) if dd=='hotpotqa' and len(done)==len(rr) else None})
  with (out/'SCOREBOARD.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=totals[0]);w.writeheader();w.writerows(totals)
 print('Saved',out)
 if any(x['status']=='error' for x in metrics):raise SystemExit(2)
if __name__=='__main__':main()
