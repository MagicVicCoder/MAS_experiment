"""Offline semantic regression probes, each launched in the matching repo environment."""
import asyncio, json, os, sys, copy, tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from shared_utils.eval.semantic_runtime import REPOS
METHOD=sys.argv[1]
os.environ['PYTHONDONTWRITEBYTECODE']='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OMP_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
for m in ['AGP','MOC','GDESIGNER']: os.environ[m+'_USE_MOCK_EMBEDDINGS']='1'
OUT=ROOT/'outputs/semantic_repair_20260911/tests'/METHOD
OUT.mkdir(parents=True,exist_ok=True)
from shared_utils.llm import LLMClient
# Any accidental real provider invocation makes the test fail before network access.
def forbidden(*a,**kw): raise AssertionError('Real provider call forbidden in offline semantic test')
LLMClient._request_with_retries=forbidden
cfg=json.loads((ROOT/'shared_utils/eval/configs/semantic_v1.json').read_text())
mock=json.loads((ROOT/'shared_utils/llm_configs/mock_llm.json').read_text())
mock['generation_defaults']={'response_text':'The answer is 4','echo_last_user':False,'temperature':0,'max_tokens':512}
mockpath=OUT/'mock.json'; mockpath.write_text(json.dumps(mock))
methodpath=OUT/'methods.json'
request={'record':{'dataset':'gsm8k','index':0,'input':{'task':'Synthetic offline semantic fixture; output four.'},'target':'4','metadata':{}},
         'agent_nums':4,'num_rounds':3,'mode':'MethodDefault','seed':42,'phase':'eval',
         'llm_config':str(mockpath),'method_config':str(methodpath),'max_time':10}
repo=ROOT/REPOS.get(METHOD,'AGP')

def save_config(): methodpath.write_text(json.dumps(cfg))

async def graph_probe():
    if METHOD in {'agentprune','gdesigner'}:
        records=[{'sample_id':'synthetic-'+str(i),'dataset':'gsm8k','input':{'task':'Offline graph-gradient fixture '+str(i)},'target':'4'} for i in range(4)]
        manifest=OUT/'train.json';manifest.write_text(json.dumps({'split':'train','source':'synthetic offline regression fixture; not benchmark training','records':records}))
        cp=OUT/'synthetic_controller.pt'
        if cp.exists(): cp.unlink()
        cfg['methods'][METHOD].update(training_manifest=str(manifest),checkpoint=str(cp),num_iterations=2,batch_size=2,imp_per_iterations=1)
        cfg['methods'][METHOD].pop('datasets',None)
        request['phase']='train'
    if METHOD=='moc': cfg['methods']['moc']['summary_config']=str(mockpath)
    save_config()
    import importlib
    entry=importlib.import_module('shared_utils.eval.repo_entrypoints.'+METHOD+'_run_one')
    result=await entry.run_case(request,repo,ROOT)
    if METHOD=='agp':
        assert result['metadata']['controller']['source']=='author_released'
        assert result['metadata']['optimized_spatial'] is True
        assert len(result['metadata']['hard_mask'])==4
        # Check each released controller loads strictly without invoking agents.
        import torch
        from AGP.graph.graph import Graph
        graph=Graph(domain='gsm8k',llm_name='mock',agent_names=['MathSolver']*4,decision_method='FinalRefer',optimized_spatial=True)
        for name in ['model_general_reasoning.pth','model_math_reasoning.pth','model_coding.pth']:
            state=torch.load(repo/name,map_location='cpu',weights_only=True)
            graph.gcn.load_state_dict(state['gcn'],strict=True);graph.mlp.load_state_dict(state['mlp'],strict=True)
        # Force alternating hard mask, and assert only selected agents execute.
        calls=[]
        class FixedGCN(torch.nn.Module):
            def forward(self,x,e): return torch.ones(4,384),torch.tensor([1.,0.,1.,0.]),torch.tensor([1.,0.,1.,0.])
        graph.gcn=FixedGCN()
        for node in list(graph.nodes.values())+[graph.decision_node]:
            async def execute(inp,node=node): calls.append(node.id);node.outputs=['The answer is 4']
            node.async_execute=execute
        await graph.arun_evaluate({'task':'offline hard mask fixture'},num_rounds=1)
        assert len(calls)==3, calls
    elif METHOD in {'agentprune','gdesigner'}:
        assert result['metadata']['updated']
        import torch
        cp=Path(result['metadata']['checkpoint']);state=torch.load(cp,map_location='cpu',weights_only=True)
        assert state['trained'] and state['mock']
        if METHOD=='agentprune':
            assert int(state['spatial_masks'].sum())<12 and int(state['temporal_masks'].sum())<16
        # Mock checkpoints are never accepted as actual trained baselines.
        request['phase']='eval'
        try: await entry.run_case(request,repo,ROOT)
        except ValueError as exc: assert 'Mock' in str(exc)
        else: raise AssertionError('mock checkpoint accepted')
    elif METHOD=='moc':
        from src.graph.graph import Graph
        graph=Graph(domain='gsm8k',llm_name='mock',agent_names=['MathSolver']*4,decision_method='FinalRefer',use_neighbor_summary=True,neighbor_hops=2)
        trace=OUT/'summary_calls.jsonl'
        if trace.exists(): trace.unlink()
        os.environ['SHARED_LLM_TRACE_JSONL']=str(trace)
        text=await graph.merge_multiple_messages(['a','math','one','b','math','two'],45)
        assert graph.summary_calls==5
        assert len(trace.read_text().splitlines())==5
        assert result['metadata']['moc_settings']['neighbor_hops']==2
    return result

if METHOD in {'agp','agentprune','gdesigner','moc'}:
    result=asyncio.run(graph_probe())
elif METHOD=='dala':
    sys.path.insert(0,str(repo/'src'))
    import torch
    from dala.models.dala_module import DALAConfig,DALALightningModule
    module=DALALightningModule(DALAConfig(n_agents=4,backend='mock'))
    torch.manual_seed(42)
    observed=[]
    def fake(ex):
        observed.append(module._sampled_alpha.detach().clone())
        return {'correct':ex,'tokens':0}
    module.run_example=fake
    before=module.alpha.detach().clone()
    opt=torch.optim.Adam([module.alpha],lr=.01)
    loss=module.training_step([True,False,True,False],0);loss.backward()
    assert module.alpha.grad is not None and module.alpha.grad.abs().sum()>0
    opt.step()
    assert not torch.equal(before,module.alpha.detach())
    assert len(observed)==4 and not torch.equal(observed[0],observed[1])
    result={'alpha_before':before.tolist(),'alpha_after':module.alpha.detach().tolist(),'grad_norm':float(module.alpha.grad.norm())}
elif METHOD=='dylan':
    save_config()
    from shared_utils.eval.repo_entrypoints.dylan_run_one import run_case
    result=run_case(request,repo,ROOT)
    assert result['metadata']['agent_roles']==['Assistant']*4
    request['record']['dataset']='mmlu'
    mock['generation_defaults']['response_text']='(A)'
    mockpath.write_text(json.dumps(mock))
    result=run_case(request,repo,ROOT)
    assert len(result['metadata']['agent_roles'])==7
else:
    from shared_utils.eval.scoring import hotpot_scores
    from shared_utils.eval.adapters.base import extract_prediction,prediction_is_correct
    from shared_utils.eval.run_logging import build_aggregate_scoreboard_row
    assert hotpot_scores('The U.S.','US')=={'em':1.0,'f1':1.0}
    assert hotpot_scores('yes indeed','yes')['f1']==0
    assert prediction_is_correct('mmlu',None,'A') is False
    assert extract_prediction('mmlu','A was rejected. Final answer: B')=='B'
    import inspect
    print(inspect.signature(build_aggregate_scoreboard_row))
    from shared_utils.eval.code_sandbox import run_python
    try: sandbox=run_python('print(2+2)',3)
    except RuntimeError as exc: sandbox={'blocked':str(exc)}
    result={'scoring':'passed','sandbox':sandbox}
(OUT/'result.json').write_text(json.dumps(result,indent=2,default=str))
print('SEMANTIC_TEST_PASS',METHOD)
