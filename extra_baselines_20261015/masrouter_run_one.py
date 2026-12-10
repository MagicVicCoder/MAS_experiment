"""Official MasRouter controller and graph, adapted to a single Qwen backbone."""
import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

from extra_runtime import answer_format, atomic, append

LLMS = [{'Name': 'Qwen/Qwen2.5-32B-Instruct', 'Description': 'The fixed local Qwen2.5 32B instruction-tuned backbone.'}]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def set_seed(seed):
    import torch
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def create_router():
    import torch
    from MAR.MasRouter.mas_router import MasRouter
    import MAR.Agent  # native import order registers Agent and FinalRefer
    from loguru import logger
    logger.remove()
    logger.add(sys.stderr, level='WARNING')
    torch.set_num_threads(1)
    import shortuuid
    shortuuid.ShortUUID.random = lambda self, length=22: ''.join(random.choices('abcdefghijkmnopqrstuvwxyz23456789', k=length))
    router = MasRouter(max_agent=4, device=torch.device('cpu'))
    for parameter in router.text_encoder.parameters():
        parameter.requires_grad_(False)
    router.text_encoder.eval()
    # Only frozen sentence/role embeddings are cached; route sampling stays native.
    original = router.encoder_roles
    cache = []
    def cached_roles():
        if not cache:
            cache.append(original())
        return cache[0]
    router.encoder_roles = cached_roles
    return router


def forward(router, record, repo, seed):
    from MAR.Agent.reasoning_profile import reasoning_profile
    from MAR.Prompts.tasks_profile import tasks_profile
    set_seed(seed)
    dataset = record['dataset']
    task_index = 0 if dataset in {'gsm8k', 'math500'} else (2 if dataset == 'humaneval_plus' else 1)
    query = record['input']['task'] + '\n\n' + answer_format(dataset)
    prompt = str(repo / f'MAR/Roles/FinalNode/adapted_{dataset}.json')
    return router([query], tasks_profile, LLMS, reasoning_profile, given_task=[task_index], prompt_file=prompt), task_index


def native_state(router):
    return {name: value.detach().cpu() for name, value in router.state_dict().items()
            if not name.startswith('text_encoder.')}


def train(request, repo, root, checkpoint):
    import torch
    import torch.nn.functional as F
    from shared_utils.eval.train_controller import load_training
    from shared_utils.eval.scoring import score_record
    import shared_utils.eval.code_sandbox as sandbox
    from safe_tools import run_python
    sandbox.run_python = run_python
    records, info = load_training(request, root)
    opts = request['_method_options']
    config = json.loads(Path(request['llm_config']).read_text())
    if config['provider'] == 'mock':
        raise ValueError('Mock training cannot create an evaluation checkpoint')
    set_seed(request['seed'])
    router = create_router()
    router.train()
    router.text_encoder.eval()
    parameters = [p for n, p in router.named_parameters() if p.requires_grad and not n.startswith('text_encoder.')]
    optimizer = torch.optim.Adam(parameters, lr=opts['lr'])
    progress_path = checkpoint.with_suffix('.progress.pt')
    start, history = 0, []
    initial = {n: p.detach().clone() for n, p in router.named_parameters()
               if n.startswith(('collab_determiner.', 'role_allocation.'))}
    if progress_path.exists():
        saved = torch.load(progress_path, map_location='cpu', weights_only=False)
        if saved['manifest_sha256'] != info['sha256']:
            raise ValueError('Training manifest changed during recovery')
        router.load_state_dict(saved['state_dict'], strict=False)
        optimizer.load_state_dict(saved['optimizer'])
        start, history, initial = saved['next_iteration'], saved['history'], saved['initial']
    order = list(range(len(records)))
    random.Random(request['seed']).shuffle(order)
    import extra_runtime
    client = extra_runtime.active_client()
    for iteration in range(start, opts['num_iterations']):
        optimizer.zero_grad()
        cases, losses = [], []
        for j in range(opts['batch_size']):
            record = records[order[(iteration * opts['batch_size'] + j) % len(order)]]
            before = len(client.calls)
            output, target_task = forward(router, record, repo, request['seed'] + iteration * opts['batch_size'] + j)
            raw, _, log_prob, task_probs, vae_loss, _ = output
            reward = score_record(record, raw[0])
            token_count = sum(c['usage'].get('total_tokens', 0) for c in client.calls[before:])
            utility = reward - 0.001 * token_count / 1024.0
            loss = (-log_prob.mean() * utility +
                    F.cross_entropy(task_probs, torch.tensor([target_task])) +
                    0.001 * vae_loss)
            losses.append(loss)
            cases.append({'sample_id': record['sample_id'], 'reward': reward, 'tokens': token_count,
                          'utility': utility, 'route': router.last_routes[0], 'raw_answer': raw[0]})
        loss = torch.stack(losses).mean()
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite controller loss')
        loss.backward()
        gradients = {}
        for prefix in ['collab_determiner.', 'role_allocation.']:
            gradients[prefix] = sum(float(p.grad.norm()) for n, p in router.named_parameters()
                                    if n.startswith(prefix) and p.grad is not None)
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in parameters):
            raise RuntimeError('Nonfinite controller gradient')
        torch.nn.utils.clip_grad_norm_(parameters, 10)
        optimizer.step()
        history.append({'iteration': iteration + 1, 'loss': float(loss.detach()),
                        'gradient_norms': gradients, 'cases': cases})
        partial = {'state_dict': native_state(router), 'optimizer': optimizer.state_dict(),
                   'next_iteration': iteration + 1, 'history': history, 'initial': initial,
                   'manifest_sha256': info['sha256']}
        temporary = progress_path.with_suffix('.tmp')
        torch.save(partial, temporary)
        os.replace(temporary, progress_path)
        atomic(checkpoint.with_suffix('.training.json'), {'training': info, 'history': history})
        print('TRAIN_UPDATE', request['record']['dataset'], iteration + 1, float(loss.detach()), flush=True)
    updated = {prefix: any(not torch.equal(initial[n], p.detach()) for n, p in router.named_parameters()
                           if n.startswith(prefix)) for prefix in ['collab_determiner.', 'role_allocation.']}
    if not all(updated.values()) or not all(any(h['gradient_norms'][prefix] > 0 for h in history) for prefix in updated):
        raise RuntimeError('Collaboration and role controllers must both have updated parameters')
    info.update(loss='Native stochastic policy gradient + task classification + 0.001 VAE; reward minus 0.001 tokens/1024',
                adaptation='Single Qwen candidate; known benchmark task family; four-agent cap; native modes and roles, excluding external Wiki/Search',
                test_overlap_checked=True, updated=updated)
    saved = {'state_dict': native_state(router), 'trained': True, 'mock': False, 'single_backbone': True,
             'dataset': request['record']['dataset'], 'training': info, 'seed': request['seed'],
             'upstream_commit': 'e005f7696fe0c0412563f6cd67f4cd3712fa2822'}
    temporary = checkpoint.with_suffix('.tmp')
    torch.save(saved, temporary)
    if checkpoint.exists():
        raise FileExistsError('Checkpoint is immutable: ' + str(checkpoint))
    os.replace(temporary, checkpoint)
    return {'metadata': {'checkpoint': str(checkpoint), 'sha256': sha(checkpoint), 'training': info}}


def evaluate(request, repo, checkpoint):
    import torch
    set_seed(request['seed'])
    router = create_router()
    if request.get('phase') == 'mock':
        state = None
    else:
        state = torch.load(checkpoint, map_location='cpu', weights_only=False)
        if not state.get('trained') or state.get('mock') or not state.get('single_backbone'):
            raise ValueError('Missing or invalid trained single-backbone checkpoint')
        if state['dataset'] != request['record']['dataset']:
            raise ValueError('Checkpoint benchmark mismatch')
        missing, extra = router.load_state_dict(state['state_dict'], strict=False)
        if extra or any(not n.startswith('text_encoder.') for n in missing):
            raise ValueError('Controller architecture mismatch')
    router.eval()
    with torch.no_grad():
        result, _ = forward(router, request['record'], repo, request['seed'])
    raw, _, log_prob, task_probs, vae_loss, agent_num = result
    route = router.last_routes[0]
    return {'raw_answer': raw[0], 'metadata': {
        'adapted_implementation': True, 'single_backbone': True, 'selected_model': LLMS[0]['Name'],
        **route, 'router_output': {'log_probability': log_prob.tolist(), 'task_probabilities': task_probs.tolist(),
                                  'agent_number_continuous': agent_num.tolist()},
        'checkpoint': str(checkpoint), 'checkpoint_sha256': sha(checkpoint) if state else None,
        'actual_agent_nums': len(route['selected_roles']), 'weights_frozen': state is not None,
        'seed': request['seed'],
        'role_pool_excludes': ['WikiSearcher'], 'native_mode_rounds': True}}


def main():
    parser = argparse.ArgumentParser()
    for name in ['input', 'output', 'repo-root', 'experiments-root']:
        parser.add_argument('--' + name, required=True)
    args = parser.parse_args()
    root, repo = Path(args.experiments_root), Path(args.repo_root)
    sys.path[:0] = [str(root), str(repo)]
    os.chdir(repo)
    os.environ['EXTRA_SENTENCE_ENCODER'] = str(root.parent / 'models/all-MiniLM-L6-v2')
    request = json.loads(Path(args.input).read_text())
    os.environ['EXTRA_LLM_CONFIG'] = request['llm_config']
    checkpoint = Path(request['checkpoint'])
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    result = train(request, repo, root, checkpoint) if request['phase'] == 'train' else evaluate(request, repo, checkpoint)
    atomic(args.output, result)


if __name__ == '__main__':
    main()
