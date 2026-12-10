"""Repo-process configuration and checkpoint lifecycle. No controller imports here."""
from pathlib import Path
import os, json, hashlib, random

REPOS = {'agp':'AGP','agentprune':'AgentPrune','moc':'MOC','gdesigner':'GDesigner','dylan':'DyLAN','dala':'Cost-Effective-Communication'}

def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def prepare(request, method, root):
    path=Path(request.get('method_config') or os.environ.get('SHARED_METHOD_CONFIG') or root/'shared_utils/eval/configs/semantic_v1.json')
    cfg=json.loads(path.read_text())
    opts=dict(cfg['methods'][method])
    opts.update(opts.pop('datasets',{}).get(request['record']['dataset'],{}))
    os.environ['SHARED_EVAL_DATASET']=request['record']['dataset']
    request['_semantic_config']=cfg
    request['_method_options']=opts
    request['seed']=int(request.get('seed',cfg['protocol']['seed']))
    request['num_rounds']=int(request.get('num_rounds',cfg['protocol']['rounds']))
    # Official role pool may require more than the common four-agent budget.
    if method=='dylan' and opts.get('roles'):
        request['agent_nums']=len(opts['roles'])
    if options_agents := opts.get('agent_nums'):
        request['agent_nums']=int(options_agents)
    random.seed(request['seed'])
    os.environ['PYTHONHASHSEED']=str(request['seed'])
    os.environ[method.upper()+'_LLM_MAX_TOKENS']=str(cfg['protocol']['max_tokens'])
    if method in {'agp','gdesigner','moc'}:
        os.environ.setdefault(method.upper()+'_SENTENCE_TRANSFORMER_MODEL',str(root/cfg['protocol']['embedding_model']))
    return opts

def seed_torch(request):
    import numpy as np, torch
    random.seed(request['seed']); np.random.seed(request['seed']); torch.manual_seed(request['seed'])

def checkpoint_path(request,root):
    name=request['_method_options'].get('checkpoint')
    if not name: raise ValueError('A trained controller checkpoint is required; train first.')
    name=name.format(dataset=request['record']['dataset'])
    p=Path(name)
    return p if p.is_absolute() else root/p

def restore_graph(graph,request,method,root):
    import torch
    if request.get('phase')=='train': return {'phase':'train','trained':False}
    p=checkpoint_path(request,root)
    if not p.is_file(): raise FileNotFoundError(f'Missing {method} controller: {p}. Evaluation of random/fixed fallback is forbidden.')
    state=torch.load(p,map_location='cpu',weights_only=True)
    if method!='agp':
        if state.get('method')!=method or not state.get('trained'): raise ValueError('Not a trained checkpoint for this method')
        if state.get('agent_nums')!=len(graph.agent_names): raise ValueError('Checkpoint agent count mismatch')
        if state.get('dataset')!=request['record']['dataset']: raise ValueError('Checkpoint training task mismatch')
        if state.get('protocol')!=request['_semantic_config']['protocol']: raise ValueError('Checkpoint protocol mismatch')
        if state.get('mock'): raise ValueError('Mock checkpoint cannot be evaluated as a trained baseline')
    if method in {'agp','gdesigner'}:
        graph.gcn.load_state_dict(state['gcn'],strict=True)
        graph.mlp.load_state_dict(state['mlp'],strict=True)
        graph.gcn.eval(); graph.mlp.eval()
        for module in (graph.gcn,graph.mlp):
            for param in module.parameters(): param.requires_grad_(False)
    else:
        with torch.no_grad():
            for key in ('spatial_logits','temporal_logits','spatial_masks','temporal_masks'):
                target=getattr(graph,key); value=state[key]
                if target.shape!=value.shape: raise ValueError('Checkpoint shape mismatch: '+key)
                target.copy_(value)
        # Learned final masks are fixed for test; no Bernoulli resampling or test-time pruning.
        graph.optimized_spatial=False; graph.optimized_temporal=False
        graph.spatial_logits.requires_grad_(False); graph.temporal_logits.requires_grad_(False)
    return {'phase':'eval','checkpoint':str(p),'sha256':sha256(p),'source':'author_released' if method=='agp' else 'trained',
            'training':state.get('training'), 'trained':True}

def graph_metadata(graph,controller):
    def value(x):
        if hasattr(x,'detach'): x=x.detach().cpu()
        return x.tolist() if hasattr(x,'tolist') else x
    return {'controller':controller,'optimized_spatial':graph.optimized_spatial,'optimized_temporal':graph.optimized_temporal,
            'spatial_mask':value(graph.spatial_masks),'temporal_mask':value(graph.temporal_masks),
            'spatial_topology':value(graph.spatial_adj_matrix),'temporal_topology':value(graph.temporal_adj_matrix),
            'topology_history':getattr(graph,'topology_history',[]),
            'hard_mask':value(getattr(graph,'last_hard_mask',None)),
            'node_roles':[n.role for n in graph.nodes.values()]}
