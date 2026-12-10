#!/usr/bin/env python3
"""Start the pinned model only on explicitly selected, sufficiently free GPUs."""
import argparse,json,subprocess,urllib.request,time,os
from pathlib import Path
R=Path(__file__).resolve().parent
def main():
 p=argparse.ArgumentParser();p.add_argument('--gpus',default='2,3,4,6');p.add_argument('--memory-utilization',type=float,default=.50);a=p.parse_args()
 cfg=json.loads((R/'shared_utils/llm_configs/qwen32b_semantic_v1.json').read_text());url='http://127.0.0.1:8003/v1/models'
 try:health=json.load(urllib.request.urlopen(url,timeout=3))
 except Exception:health=None
 if health:
  if not any(x['id']==cfg['model']['name'] and cfg['model']['revision'] in x['root'] and x.get('max_model_len',0)>=16384 for x in health['data']):raise RuntimeError('Port 8003 hosts a different model/configuration; no process was changed')
  print('Matching Qwen service is already available on localhost:8003');return
 ids=a.gpus.split(',')
 if len(set(ids))!=len(ids) or len(ids) not in [2,4,8]:p.error('Use 2, 4 or 8 distinct GPU IDs')
 if not 0<a.memory_utilization<1:p.error('memory utilization must be between 0 and 1')
 stats=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.total,memory.free,name','--format=csv,noheader,nounits'],text=True)
 gpus={line.split(',')[0].strip():line.split(',') for line in stats.splitlines()}
 for i in ids:
  if i not in gpus:raise RuntimeError('Unknown GPU '+i)
  _,total,free,*_=gpus[i];need=float(total)*a.memory_utilization+1024
  if float(free)<need:raise RuntimeError(f'GPU {i} free={free.strip()} MiB; need at least {int(need)} MiB. Choose other GPUs or wait; no existing jobs were stopped.')
 # Approximate BF16 weights plus runtime/KV overhead; vLLM does the definitive check.
 if sum(float(gpus[i][1])*a.memory_utilization for i in ids)<85000:raise RuntimeError('Selected allocation below conservative 85 GB model+runtime budget')
 out=R/'outputs/qwen_service'/time.strftime('%Y%m%d-%H%M%S');out.mkdir(parents=True)
 command=['/data/conda/envs/agentlab/bin/python','-m','vllm.entrypoints.openai.api_server','--model',cfg['model']['model_path'],'--served-model-name',cfg['model']['name'],'--host','127.0.0.1','--port','8003','--tensor-parallel-size',str(len(ids)),'--dtype','bfloat16','--max-model-len','16384','--max-num-seqs','1','--gpu-memory-utilization',str(a.memory_utilization),'--enforce-eager']
 env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=a.gpus,LD_LIBRARY_PATH='/data/conda/envs/agentlab/lib',PYTHONDONTWRITEBYTECODE='1')
 with (out/'vllm.log').open('w') as log:proc=subprocess.Popen(command,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,cwd=R)
 (out/'receipt.json').write_text(json.dumps({'pid':proc.pid,'gpus':ids,'command':command,'snapshot':cfg['model']['revision'],'prelaunch_gpu_memory':gpus},indent=2))
 print('Started PID',proc.pid,'; startup takes a few minutes. Log:',out/'vllm.log')
if __name__=='__main__':main()
