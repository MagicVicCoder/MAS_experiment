"""Offline import/API regression check, run in each repository's own environment."""
import os,sys,importlib,inspect
from pathlib import Path
root=Path('/data/users/zjj/tracer/experiments');method=sys.argv[1]
repos={'moc':('MOC','src'),'agp':('AGP','AGP'),'agentprune':('AgentPrune','AgentPrune'),'gdesigner':('GDesigner','GDesigner')}
repo,pkg=repos[method];sys.path[:0]=[str(root/repo),str(root)]
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
import socket
def forbidden(*args,**kwargs):raise AssertionError('Network access forbidden in import regression test')
socket.socket.connect=forbidden
entry=importlib.import_module('shared_utils.eval.repo_entrypoints.'+method+'_run_one')
for dataset in ['mmlu','mmlu_pro','gsm8k','math500','hotpotqa','humaneval_plus']:
 os.environ['SHARED_EVAL_DATASET']=dataset
 domain,agent,decision=entry.task_defaults(dataset)
 entry.import_required_modules(domain=domain,agent_name=agent,decision_method=decision)
 print('IMPORT_PASS',method,dataset,flush=True)
cls=importlib.import_module(pkg+'.prompt.mmlu_prompt_set').MMLUPromptSet
names=['get_constraint','get_direct_constraint' if method=='moc' else 'get_analyze_constraint','get_decision_constraint','get_adversarial_answer_prompt']
for dataset in ['mmlu','mmlu_pro']:
 os.environ['SHARED_EVAL_DATASET']=dataset
 role=cls.get_role()
 for name in names:
  fn=getattr(cls,name)
  args=([role] if name in ['get_analyze_constraint'] or (method=='moc' and name=='get_constraint') else ['test question'] if name=='get_adversarial_answer_prompt' else [])
  if method=='moc' and name=='get_adversarial_answer_prompt':args=[{'task':'test question','wrong_answer':'A'}]
  assert isinstance(fn(*args),str),(method,name)
 print('API_PASS',method,dataset,flush=True)
