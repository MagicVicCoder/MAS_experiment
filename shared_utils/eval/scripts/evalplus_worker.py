import json,resource,hashlib,re
resource.setrlimit(resource.RLIMIT_CPU,(500,510))
resource.setrlimit(resource.RLIMIT_FSIZE,(536870912,536870912))
from evalplus.data import get_human_eval_plus
from evalplus.evaluate import get_groundtruth,check_correctness
def main():
 req=json.load(open('/input.json'));problems=get_human_eval_plus()
 task_id=req['task_id']
 if task_id not in problems:
  match=re.fullmatch(r'HumanEval_(\d+)_(.+)',task_id)
  if match:
   candidate=f'HumanEval/{match.group(1)}'
   if candidate in problems and problems[candidate]['entry_point']==match.group(2):task_id=candidate
 p=problems[task_id]
 source=req['solution']
 # Body-only completions need the official function signature and imports.
 if ('def '+p['entry_point']+'(') not in source:source=p['prompt']+source
 oracle=get_groundtruth({p['task_id']:p},'one-'+hashlib.sha256(p['task_id'].encode()).hexdigest(),[])
 result=check_correctness('humaneval',0,p,source,oracle[p['task_id']],fast_check=True)
 print('SCORE_JSON='+json.dumps({'correct':result['base'][0]=='pass' and result['plus'][0]=='pass','base_status':result['base'][0],'plus_status':result['plus'][0],'evalplus_version':'0.3.1','dataset_version':'v0.1.10','task_id':p['task_id']}))
if __name__=='__main__':main()
