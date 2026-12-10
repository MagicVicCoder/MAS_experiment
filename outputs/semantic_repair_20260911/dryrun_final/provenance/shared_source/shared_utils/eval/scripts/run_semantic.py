#!/usr/bin/env python3
"""Plan defaults to zero model calls. --execute is explicit and never used by repair."""
import argparse, json, os, sys, subprocess, shlex, time, hashlib
from pathlib import Path
from dataclasses import asdict
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from shared_utils.eval.semantic_runtime import REPOS, prepare, sha256, checkpoint_path
from shared_utils.eval.datasets import load_eval_records,SUPPORTED_DATASETS
from shared_utils.eval.train_controller import load_training


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--methods',nargs='+',choices=list(REPOS),default=list(REPOS))
    parser.add_argument('--datasets',nargs='+',choices=list(SUPPORTED_DATASETS),default=list(SUPPORTED_DATASETS))
    parser.add_argument('--phase',choices=['train','eval'],default='eval')
    parser.add_argument('--method-config',default=str(ROOT/'shared_utils/eval/configs/semantic_v1.json'))
    parser.add_argument('--llm-config',default=str(ROOT/'shared_utils/llm_configs/qwen32b_semantic_v1.json'))
    parser.add_argument('--output',required=True)
    parser.add_argument('--limit',type=int,default=100)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args()
    if args.execute and args.dry_run: parser.error('Choose --execute or --dry-run')
    if args.limit<1: parser.error('--limit must be positive')
    out=Path(args.output).resolve()
    if (out/'plan.json').exists(): raise FileExistsError('Choose a new output directory; plans/results are immutable')
    out.mkdir(parents=True,exist_ok=True)
    cfg=json.loads(Path(args.method_config).read_text()); protocol=cfg['protocol']
    llm=json.loads(Path(args.llm_config).read_text())
    if not llm.get('enforce_generation_defaults') or any(llm['generation_defaults'].get(k)!=protocol[k] for k in ['temperature','top_p','max_tokens']):
        raise ValueError('Use a protocol-locked LLM config')
    model=llm['model']
    if model['name']!=protocol['model'] or model.get('revision')!=protocol['snapshot']: raise ValueError('Model snapshot mismatch')
    plan={'schema_version':1,'argv':sys.argv,'protocol':protocol,'phase':args.phase,'dry_run':not args.execute,'llm_calls':0,
          'method_config':str(Path(args.method_config).resolve()),'method_config_sha256':sha256(args.method_config),
          'llm_config':str(Path(args.llm_config).resolve()),'llm_config_sha256':sha256(args.llm_config),
          'combinations':[],'provenance':{}}
    # Git diff stays on the server; never read or copy credentials/untracked environment files.
    prov=out/'provenance';prov.mkdir()
    for method,directory in REPOS.items():
        if method not in args.methods: continue
        commit=subprocess.check_output(['git','-C',str(ROOT/directory),'rev-parse','HEAD'],text=True).strip()
        diff=prov/(method+'.diff')
        with diff.open('w') as f: subprocess.run(['git','-C',str(ROOT/directory),'diff','--','*.py','*.md','*.sh'],stdout=f,check=True)
        plan['provenance'][method]={'commit':commit,'diff':str(diff),'diff_sha256':sha256(diff)}
    # Shared runner has no Git history: hash source files and keep a source snapshot on the server.
    import shutil
    hashes={}
    for folder in [ROOT/'shared_utils/eval',ROOT/'shared_utils/llm']:
        for src in folder.rglob('*.py'):
            rel=src.relative_to(ROOT);dest=prov/'shared_source'/rel;dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(src,dest);hashes[str(rel)]=sha256(src)
    plan['shared_source_sha256']=hashes
    for dataset in args.datasets:
        records=load_eval_records(dataset,repo_root=ROOT/'AGP')[:args.limit]
        ids=[]
        for record in records:
            raw=record.metadata.get('raw',{})
            identity=record.metadata.get('name') or record.metadata.get('id') or raw.get('_id') or raw.get('id') or str(record.index)
            task_hash=hashlib.sha256(record.input['task'].encode()).hexdigest()
            ids.append({'id':str(identity),'index':record.index,'task_sha256':task_hash})
        manifest={'dataset':dataset,'records':ids,'source_path':records[0].metadata.get('source_path'),
                  'source_sha256':sha256(records[0].metadata['source_path'])}
        (out/(dataset+'_sample_ids.json')).write_text(json.dumps(manifest,indent=2))
        for method in args.methods:
            if args.phase=='train' and method not in {'agentprune','gdesigner','dala'}: continue
            request={'record':asdict(records[0]),'method_config':str(Path(args.method_config).resolve()),
                     'llm_config':str(Path(args.llm_config).resolve()),'agent_nums':protocol['agents'],'num_rounds':protocol['rounds'],
                     'mode':'MethodDefault','seed':protocol['seed'],'max_time':300,'phase':args.phase}
            opts=prepare(request,method,ROOT)
            blockers=[]
            if method in {'agentprune','gdesigner','dala'}:
                if args.phase=='train':
                    try: load_training(request,ROOT)
                    except Exception as exc: blockers.append(str(exc))
                elif not checkpoint_path(request,ROOT).is_file(): blockers.append('trained controller missing: '+str(checkpoint_path(request,ROOT)))
            if method=='agp':
                p=checkpoint_path(request,ROOT)
                if not p.is_file(): blockers.append('released checkpoint missing: '+str(p))
            if method=='moc': blockers.append('verify gemma2:9b service, pin its digest, and run summarizer preflight before real eval')
            if dataset=='humaneval_plus': blockers.append('requires pinned EvalPlus installation/cache and isolated code execution preflight')
            # Dry-run cannot prove a running vLLM serves the named snapshot.
            blockers.append('verify vLLM service process uses pinned Qwen snapshot and supports prompt + 512 tokens')
            if args.phase=='train':
                # Train on the manifest, never on this planning placeholder record.
                request['record']={'dataset':dataset,'index':-1,'input':{'task':''},'target':'','metadata':{}}
            combo=out/method/dataset;combo.mkdir(parents=True)
            reqpath=combo/'request.json';respath=combo/'result.json'
            request.pop('_semantic_config',None);request.pop('_method_options',None)
            reqpath.write_text(json.dumps(request,indent=2))
            command=[str(ROOT/REPOS[method]/'.conda_env/bin/python'),str(ROOT/'shared_utils/eval/repo_entrypoints'/f'{method}_run_one.py'),
                     '--input',str(reqpath),'--output',str(respath),'--repo-root',str(ROOT/REPOS[method]),'--experiments-root',str(ROOT)]
            item={'method':method,'dataset':dataset,'phase':args.phase,'settings':opts,'agents':request['agent_nums'],'rounds':request['num_rounds'],
                  'sample_manifest':str(out/(dataset+'_sample_ids.json')),'request':str(reqpath),'command':command,'shell_command':shlex.join(command),
                  'status':'needs_preflight','blockers':blockers,'planned_cases':len(records) if args.phase=='eval' else None}
            plan['combinations'].append(item)
    (out/'plan.json').write_text(json.dumps(plan,indent=2))
    # The review command is a single-case entrypoint; full eval command carries same sample range.
    commands=[]
    for item in plan['combinations']:
        commands.append('# '+item['method']+'/'+item['dataset']+' '+args.phase)
        commands.append('# BLOCKERS: '+'; '.join(item['blockers']))
        commands.append(item['shell_command'])
    (out/'commands.sh').write_text('set -euo pipefail\n# Review-only commands. Resolve plan.json blockers before execution.\n'+'\n'.join(commands)+'\n')
    print(json.dumps({'plan':str(out/'plan.json'),'combinations':len(plan['combinations']),'dry_run':not args.execute,'llm_calls':0}))
    if args.execute:
        raise RuntimeError('This planner never executes unresolved preflights. Use the reviewed commands after satisfying plan blockers.')
    return 0

if __name__=='__main__': raise SystemExit(main())
