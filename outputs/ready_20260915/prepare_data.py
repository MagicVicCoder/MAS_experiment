from pathlib import Path
import subprocess,json,hashlib,random,sys
R=Path('/data/users/zjj/tracer/experiments');sys.path.insert(0,str(R))
import pyarrow.parquet as pq
from shared_utils.eval.datasets import load_eval_records,SUPPORTED_DATASETS
from shared_utils.eval.datasets.loader import _format_hotpot_context
from shared_utils.eval.math_scoring import extract_answer
O=R/'outputs/manifests/ready';O.mkdir(parents=True,exist_ok=True)
C=R/'outputs/ready_20260915/data';C.mkdir(parents=True,exist_ok=True)
sources={
'mmlu':('cais/mmlu','c30699e8356da336a370243923dbaf21066bb9fe','all/validation-00000-of-00001.parquet'),
'mmlu_pro':('TIGER-Lab/MMLU-Pro','b189ec765aa7ed75c8acfea42df31fdae71f97be','data/validation-00000-of-00001.parquet'),
'math500':('EleutherAI/hendrycks_math','21a5633873b6a120296cce3e2df9d5550074f4a3','algebra/train-00000-of-00001.parquet'),
'hotpotqa':('hotpotqa/hotpot_qa','1908d6afbbead072334abe2965f91bd2709910ab','distractor/train-00000-of-00002.parquet'),
'humaneval_plus':('google-research-datasets/mbpp','4bb6404fdc6cacfda99d4ac4205087b89d32030c','full/train-00000-of-00001.parquet')}
def norm(t):return ' '.join(str(t).lower().split())
held=set()
for d in SUPPORTED_DATASETS:
 for r in load_eval_records(d,repo_root=R/'AGP'):
  raw=r.metadata.get('raw',{})
  held.add(norm(raw.get('question') or raw.get('problem') or raw.get('prompt') or r.input['task']))
for d in SUPPORTED_DATASETS:
 if d=='gsm8k':
  p=Path('/data/users/zjj/CIKM-DAGP/datasets/gsm8k/train.jsonl');rows=[json.loads(l) for l in p.read_text().splitlines() if l.strip()];source={'path':str(p),'corpus':'GSM8K train'}
 else:
  repo,rev,file=sources[d];p=C/(d+'.parquet');url=f'https://hf-mirror.com/datasets/{repo}/resolve/{rev}/{file}'
  if not p.exists():
   tmp=p.with_suffix('.part');subprocess.run(['curl','-fL','--retry','3','--max-time','600',url,'-o',str(tmp)],check=True);tmp.rename(p)
  rows=pq.read_table(p).to_pylist();source={'repository':repo,'revision':rev,'file':file,'url':url}
 source['sha256']=hashlib.sha256(p.read_bytes()).hexdigest()
 random.Random(42).shuffle(rows);records=[];seen=set();excluded=0
 for i,row in enumerate(rows):
  question=row.get('question') or row.get('problem') or row.get('text') or ''
  if norm(question) in held or norm(question) in seen:excluded+=1;continue
  seen.add(norm(question));inp={'task':question};tests=None
  if d in ['mmlu','mmlu_pro']:
   options=dict(zip('ABCDEFGHIJ',row.get('choices',row.get('options',[]))));inp={'task':question+'\n'+'\n'.join(f'Option {k}: {v}' for k,v in options.items()),'options':options}
   answer=row['answer'];target='ABCDEFGHIJ'[answer] if isinstance(answer,int) else answer
  elif d=='gsm8k':target=row['answer'].split('####')[-1].strip().replace(',','')
  elif d=='math500':
   target=extract_answer(row['solution'])
   if not target:continue
  elif d=='hotpotqa':inp={'task':f'Question: {question}\n\nContext:\n'+_format_hotpot_context(row['context']),'question':question,'context':row['context']};target=row['answer']
  else:inp={'task':'Write Python code satisfying this task. Return a complete function definition.\n'+question};target='';tests='\n'.join(row['test_list'])
  record={'sample_id':f'{d}-independent-'+str(row.get('id',row.get('task_id',row.get('question_id',i)))),'dataset':d,'input':inp,'target':target}
  if tests:record['training_tests']=tests
  records.append(record)
  if len(records)>=128:break
 data={'split':'validation' if d in ['mmlu','mmlu_pro'] else 'train','source':source,'records':records,'seed':42,'overlap_policy':'normalized question compared to every shared evaluation corpus','excluded':excluded}
 if d=='humaneval_plus':data['transfer_note']='MBPP independent train corpus for coding controller; not HumanEval test training.'
 if d=='math500':data['transfer_note']='MATH algebra training subset; no MATH-500 test questions.'
 (O/(d+'.json')).write_text(json.dumps(data,ensure_ascii=False,indent=2));print(d,len(records),flush=True)
