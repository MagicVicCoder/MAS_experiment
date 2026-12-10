"""Small-controller training inside each repository environment; never trains Qwen.
AgentPrune/GDesigner use the released train_mmlu.py REINFORCE loss and parameter scope.
"""
import copy, json, random, os
from pathlib import Path
from shared_utils.eval.semantic_runtime import sha256, checkpoint_path
from shared_utils.eval.scoring import score_record


def fingerprint(record):
    import hashlib
    return hashlib.sha256(' '.join(record['input']['task'].split()).encode()).hexdigest()

def load_training(request, root):
    options=request['_method_options']
    manifest=options.get('training_manifest')
    if not manifest: raise ValueError('Set an independent training_manifest; shared test files cannot be used for training')
    path=Path(manifest); path=path if path.is_absolute() else root/path
    data=json.loads(path.read_text())
    if data.get('split') not in {'train','dev','validation'} or not data.get('source'):
        raise ValueError('Training manifest needs explicit train/dev split and source provenance')
    records=data.get('records',[])
    if not records: raise ValueError('Empty training manifest')
    dataset=request['record']['dataset']
    if any(r.get('dataset')!=dataset or not r.get('sample_id') for r in records):
        raise ValueError('Training records need matching dataset, sample_id, input and target')
    if len({r['sample_id'] for r in records}) != len(records): raise ValueError('Duplicate training IDs')
    from shared_utils.eval.datasets import load_eval_records, SUPPORTED_DATASETS
    from dataclasses import asdict
    # Compare against all held-out corpora, not only the selected first 100 test cases.
    test_fingerprints=set()
    test_ids=set()
    for name in SUPPORTED_DATASETS:
        for rec in load_eval_records(name,repo_root=root/'AGP'):
            d=asdict(rec); test_fingerprints.add(fingerprint(d))
            identity=rec.metadata.get('name') or rec.metadata.get('id') or rec.metadata.get('raw',{}).get('_id')
            if identity: test_ids.add((name,str(identity)))
    if any(fingerprint(r) in test_fingerprints or (dataset,str(r['sample_id'])) in test_ids for r in records):
        raise ValueError('Training/test overlap detected')
    info={'manifest':str(path),'sha256':sha256(path),'split':data['split'],'source':data['source'],
          'sample_ids':[r['sample_id'] for r in records],'fingerprints':[fingerprint(r) for r in records],
          'lr':options['lr'],'num_iterations':options['num_iterations'],'batch_size':options['batch_size'],
          'imp_per_iterations':options.get('imp_per_iterations'),'pruning_rate':options.get('pruning_rate'),
          'seed':request['seed'],'loss':'negative log probability times task reward'}
    return records,info


def save_state(state,request,method,root,info,history,updated):
    import torch
    path=checkpoint_path(request,root); path.parent.mkdir(parents=True,exist_ok=True)
    state.update(method=method,dataset=request['record']['dataset'],agent_nums=request['agent_nums'],
                 trained=bool(updated),protocol=request['_semantic_config']['protocol'],training=info,
                 mock=json.loads(Path(request['llm_config']).read_text()).get('provider')=='mock')
    log_path=path.with_suffix('.training.json')
    log_path.write_text(json.dumps({'training':info,'updated':updated,'history':history},indent=2))
    if not updated: raise RuntimeError('Controller parameters never changed; diagnostic saved, no trained checkpoint published')
    if path.exists(): raise FileExistsError('Refusing to overwrite controller; select a new checkpoint path: '+str(path))
    tmp=path.with_suffix('.tmp'); torch.save(state,tmp); os.replace(tmp,path)
    return {'raw_answer':None,'metadata':{'phase':'train','checkpoint':str(path),'sha256':sha256(path),'training':info,'updated':updated}}


async def train_graph(graph, request, method, root):
    import torch
    records,info=load_training(request,root); options=request['_method_options']
    if method=='agentprune': params=[graph.spatial_logits,graph.temporal_logits]
    else:
        graph.gcn.train()
        for p in graph.mlp.parameters(): p.requires_grad_(False)
        params=list(graph.gcn.parameters())  # released optimizer intentionally trains only GCN
    optimizer=torch.optim.Adam(params,lr=options['lr'])
    original=[p.detach().clone() for p in params]
    order=list(range(len(records))); random.Random(request['seed']).shuffle(order)
    history=[]
    for iteration in range(options['num_iterations']):
        losses=[]; cases=[]
        for j in range(options['batch_size']):
            record=records[order[(iteration*options['batch_size']+j)%len(order)]]
            realized=copy.deepcopy(graph)
            if method=='agentprune':
                realized.spatial_logits=graph.spatial_logits; realized.temporal_logits=graph.temporal_logits
            else: realized.gcn=graph.gcn; realized.mlp=graph.mlp
            error=None
            try:
                raw,log_prob=await realized.arun(record['input'],num_rounds=request['num_rounds'],max_time=request.get('max_time',120))
                reward=score_record(record,raw)
                loss=-log_prob*reward
            except Exception as exc:
                reward=0.0; error=str(exc)
                loss=sum(p.sum()*0 for p in params)
            losses.append(loss);cases.append({'sample_id':record['sample_id'],'reward':reward,'error':error})
        loss=torch.stack(losses).mean(); optimizer.zero_grad(); loss.backward()
        grad_norm=sum(float(p.grad.norm()) for p in params if p.grad is not None)
        if not torch.isfinite(loss) or any(p.grad is not None and not torch.isfinite(p.grad).all() for p in params):
            raise RuntimeError('Non-finite controller gradient')
        optimizer.step()
        if method=='agentprune' and (iteration+1)%options['imp_per_iterations']==0:
            graph.update_masks(options['pruning_rate'])
        history.append({'iteration':iteration+1,'loss':float(loss.detach()),'grad_norm':grad_norm,'cases':cases})
    updated=any(not torch.equal(a,p.detach()) for a,p in zip(original,params))
    if method=='agentprune':
        state={key:getattr(graph,key).detach().cpu() for key in ['spatial_logits','temporal_logits','spatial_masks','temporal_masks']}
        info['optimized_spatial']=True; info['optimized_temporal']=True
        info['final_spatial_mask']=state['spatial_masks'].tolist(); info['final_temporal_mask']=state['temporal_masks'].tolist()
    else: state={'gcn':graph.gcn.state_dict(),'mlp':graph.mlp.state_dict()}
    return save_state(state,request,method,root,info,history,updated)


def train_dala(module,request,root,prompt_fn,task_fn):
    import torch
    from dala.data.datamodule import Example
    records,info=load_training(request,root); options=request['_method_options']
    examples=[]; record_by_id={r['sample_id']:r for r in records}
    for record in records:
        prompt,_=prompt_fn(record['dataset'],record['input']['task'])
        examples.append(Example(id=record['sample_id'],prompt=prompt,answer=str(record['target']),task=task_fn(record['dataset']),meta={}))
    module.reward_fn=lambda ex,out: score_record(record_by_id[ex.id],[out['prediction']])
    optimizer=torch.optim.Adam([module.alpha],lr=options['lr']); original=module.alpha.detach().clone()
    module.train(); history=[]
    for iteration in range(options['num_iterations']):
        batch=[examples[(iteration*options['batch_size']+j)%len(examples)] for j in range(options['batch_size'])]
        loss=module.training_step(batch,iteration); optimizer.zero_grad(); loss.backward()
        if not torch.isfinite(loss) or module.alpha.grad is None or not torch.isfinite(module.alpha.grad).all():
            raise RuntimeError('Invalid DALA alpha gradient')
        grad=float(module.alpha.grad.norm());optimizer.step()
        with torch.no_grad(): module.alpha.clamp_(min=1e-3)
        history.append({'iteration':iteration+1,'loss':float(loss.detach()),'grad_norm':grad,'alpha':module.alpha.detach().tolist(),
                        'rewards':module.last_training_rewards})
    info['loss']='sampled-lognormal REINFORCE; repaired released zero-gradient surrogate';info['exploration_std']=0.1
    return save_state({'alpha':module.alpha.detach().cpu()},request,'dala',root,info,history,not torch.equal(original,module.alpha.detach()))
