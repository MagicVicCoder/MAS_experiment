"""Persistent, resumable evaluation of three methods on the original frozen IDs."""
import argparse
import csv
import dataclasses
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from extra_runtime import atomic, append

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATASETS = ['mmlu', 'mmlu_pro', 'gsm8k', 'math500', 'hotpotqa', 'humaneval_plus']
REPOS = {'php': 'PHP', 'llm_debate': 'LLMDebate', 'masrouter': 'MasRouter'}
COMMITS = {'php': 'aca5acc6bbdede3eee79d7e4f6b0445f5f9b4c43',
           'llm_debate': 'f9c71d16e08bac1d30757511c5c7d231f34b4afc',
           'masrouter': 'e005f7696fe0c0412563f6cd67f4cd3712fa2822'}
sys.path.insert(0, str(ROOT))


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()] if Path(path).exists() else []


def service_health():
    response = json.load(urllib.request.urlopen('http://127.0.0.1:8003/v1/models', timeout=15))
    model = next(model for model in response['data'] if model['id'] == 'Qwen/Qwen2.5-32B-Instruct')
    if '5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd' not in model['root'] or model['max_model_len'] < 16384:
        raise RuntimeError('Qwen model revision or context window mismatch')
    return response


def initialize(out):
    from shared_utils.eval.datasets import load_eval_records
    if (out / 'frozen_records.json').exists():
        frozen = read(out / 'frozen_records.json')
        manifest = read(out / 'provenance.json')
        if sha(out / 'frozen_records.json') != manifest['frozen_records_sha256']:
            raise ValueError('Frozen records changed')
        return frozen
    out.mkdir(parents=True, exist_ok=True)
    original = ROOT / 'outputs/ready_runs/six-baselines-v1/plan.json'
    plans, frozen = read(original), {}
    for dataset in DATASETS:
        candidates = [plan['sample_ids'] for plan in plans if plan['dataset'] == dataset]
        expected = candidates[0]
        if len(expected) != 100 or any(candidate != expected for candidate in candidates):
            raise ValueError('Original six methods do not share the same 100 IDs')
        corpus = {record.index: record for record in load_eval_records(dataset, repo_root=ROOT / 'AGP')}
        frozen[dataset] = []
        for item in expected:
            record = corpus[item['index']]
            fingerprint = hashlib.sha256(json.dumps(record.input, sort_keys=True).encode()).hexdigest()
            if fingerprint != item['input_sha256']:
                raise ValueError(f'Dataset drift: {dataset}/{item["index"]}')
            encoded = dataclasses.asdict(record)
            encoded.update(sample_id=item['id'], input_sha256=fingerprint)
            frozen[dataset].append(encoded)
    atomic(out / 'frozen_records.json', frozen)
    atomic(out / 'llm.json', read(ROOT / 'shared_utils/llm_configs/qwen32b_semantic_v1.json'))
    atomic(out / 'provenance.json', {
        'original_plan': str(original), 'original_plan_sha256': sha(original),
        'frozen_records_sha256': sha(out / 'frozen_records.json'), 'upstream_commits': COMMITS,
        'protocol': {'unique_questions': 600, 'method_question_records': 1800,
                     'model': 'Qwen/Qwen2.5-32B-Instruct', 'temperature': 0, 'top_p': 1,
                     'max_tokens': 512, 'max_agents': 4, 'max_rounds': 3, 'seed': 42,
                     'implementation': 'adapted', 'masrouter_single_backbone': True},
        'source_files': {str(path.relative_to(HERE)): sha(path) for path in HERE.glob('*.py')},
        'scorer_files': {str(path.relative_to(ROOT)): sha(path) for path in [
            ROOT / 'shared_utils/eval/adapters/base.py', ROOT / 'shared_utils/eval/scoring.py',
            ROOT / 'shared_utils/eval/math_scoring.py', ROOT / 'shared_utils/eval/scripts/score_code_ready.py',
            ROOT / 'shared_utils/eval/scripts/evalplus_worker.py']},
        'latency_note': 'Shared hardware; E2E includes wrapper, process startup and scoring; pooled call quantiles. Observational only.'})
    receipt = ROOT / 'outputs/qwen_service/additional-baselines-20261015/receipt.json'
    if receipt.exists():
        atomic(out / 'service_launch.json', read(receipt))
    atomic(out / 'service.json', service_health())
    return frozen


def environment(dest, out):
    env = os.environ.copy()
    for key in list(env):
        if key.endswith('_USE_MOCK_EMBEDDINGS'):
            env.pop(key)
    env.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               PYTHONHASHSEED='42', PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               PYTHONPATH=str(HERE) + ':' + str(ROOT), SHARED_LLM_TRACE_JSONL=str(dest / 'llm_trace.jsonl'),
               EXTRA_DIALOGUE_JSONL=str(dest / 'dialogue.jsonl'), EXTRA_LLM_CONFIG=str(out / 'llm.json'))
    return env


def execute(method, record, phase, dest, out):
    service_health()
    shared_versions = out / 'frozen_shared_versions.json'
    if shared_versions.exists():
        for relative, expected in read(shared_versions).items():
            if sha(ROOT / relative) != expected:
                raise ValueError('Shared client/scorer drift: ' + relative)
    dest.mkdir(parents=True, exist_ok=False)
    receipt = ROOT / 'outputs/qwen_service/additional-baselines-20261015/receipt.json'
    atomic(dest / 'service_receipt.json', read(receipt))
    repo = HERE / 'upstream' / REPOS[method]
    input_record = {k: v for k, v in record.items() if k not in {'target', 'training_tests', 'metadata'}}
    request = {'method': method, 'record': input_record,
               'phase': phase, 'agent_nums': 4, 'num_rounds': 3, 'seed': 42, 'llm_config': str(out / 'llm.json'),
               'checkpoint': str(out / 'controllers' / (record['dataset'] + '.pt'))}
    if phase == 'train':
        # Only the manifest loader inside the method has access to training answers.
        request['_method_options'] = {
            'training_manifest': str(ROOT / 'outputs/manifests/ready' / (record['dataset'] + '.json')),
            'num_iterations': 10, 'batch_size': 4, 'lr': 0.001}
    atomic(dest / 'request.json', request)
    entry = 'masrouter_run_one.py' if method == 'masrouter' else 'prompt_run_one.py'
    request['source_versions'] = {str(path.relative_to(HERE)): sha(path)
                                  for path in [HERE / entry, HERE / 'extra_runtime.py', HERE / 'safe_tools.py', Path(__file__)]}
    atomic(dest / 'request.json', request)
    command = [str(repo / '.conda_env/bin/python'), str(HERE / entry), '--input', str(dest / 'request.json'),
               '--output', str(dest / 'response.json'), '--repo-root', str(repo), '--experiments-root', str(ROOT)]
    atomic(dest / 'command.json', command)
    start = time.monotonic()
    with (dest / 'process.log').open('w') as log:
        subprocess.run(['timeout', '--kill-after=15s', '86400s' if phase == 'train' else '7200s', *command],
                       stdout=log, stderr=subprocess.STDOUT, env=environment(dest, out), check=True)
    return read(dest / 'response.json'), start


def call_audit(dest, method, result):
    from shared_utils.eval.run_logging import summarize_trace_rows
    trace = rows(dest / 'llm_trace.jsonl')
    dialogue = rows(dest / 'dialogue.jsonl')
    if not trace or len(trace) != len(dialogue):
        raise ValueError('Trace/dialogue call count mismatch')
    usage = summarize_trace_rows(trace)
    if usage['failed_llm_calls'] or usage['llm_calls'] != usage['http_attempts']:
        raise ValueError('Failed or retried HTTP calls; recover this fixed sample as a new attempt')
    if usage['total_tokens'] != usage['input_tokens'] + usage['output_tokens']:
        raise ValueError('Token accounting mismatch')
    if any(t.get('total_tokens') != t.get('prompt_tokens') + t.get('completion_tokens') for t in trace):
        raise ValueError('Per-call token mismatch')
    if any(d['model'] != 'Qwen/Qwen2.5-32B-Instruct' for d in dialogue):
        raise ValueError('Unexpected response model')
    for call, message in zip(trace, dialogue):
        for field in ['prompt_tokens', 'completion_tokens', 'total_tokens']:
            if call[field] != message['usage'][field]:
                raise ValueError('Dialogue and HTTP trace usage disagree')
    for call in trace:
        parameters = call['request_parameters']
        if parameters.get('temperature') != 0 or parameters.get('top_p') != 1 or parameters.get('max_tokens') != 512:
            raise ValueError('Generation settings differ from the agreed protocol')
    metadata = result['metadata']
    if method == 'llm_debate' and (len(trace) != 13 or len(metadata['rounds']) != 3):
        raise ValueError('Debate needs 4*3+1 calls')
    if method == 'php' and (len(trace) != len(metadata['hint_chain']) or not 1 <= len(trace) <= 3):
        raise ValueError('PHP hint-chain mismatch')
    if method == 'masrouter' and (not metadata['single_backbone'] or not metadata['weights_frozen'] or
                                  not metadata['selected_mode'] or not metadata['selected_roles']):
        raise ValueError('Missing frozen MasRouter routing evidence')
    if method == 'masrouter' and (not 1 <= len(metadata['selected_roles']) <= 4 or metadata['num_rounds'] > 3 or
                                  metadata['seed'] != 42 or set(metadata['selected_models']) != {'Qwen/Qwen2.5-32B-Instruct'}):
        raise ValueError('MasRouter routing exceeds the agreed budget or uses an unexpected model/seed')
    return usage


def evaluate(method, record, phase, out):
    from shared_utils.eval.adapters.base import extract_prediction, prediction_is_correct
    parent = out / phase / method / record['dataset'] / str(record['index'])
    final = parent / 'final.json'
    if final.exists():
        return read(final)
    parent.mkdir(parents=True, exist_ok=True)
    existing = list(parent.glob('attempt-*'))
    dest = parent / f'attempt-{len(existing)+1:03d}'
    row = {'method': method, 'benchmark': record['dataset'], 'dataset': record['dataset'],
           'index': record['index'], 'sample_id': record['sample_id'], 'input_sha256': record['input_sha256'],
           'attempt': len(existing) + 1, 'attempt_directory': str(dest), 'status': 'error', 'phase': phase}
    start = time.monotonic()
    try:
        result, _ = execute(method, record, phase, dest, out)
        usage = call_audit(dest, method, result)
        raw = result['raw_answer']
        prediction = extract_prediction(record['dataset'], raw)
        # A completed, nonempty generation with an unparseable answer is a wrong answer,
        # not an infrastructure failure and never eligible for correctness-based retry.
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError('No final generation')
        correct = prediction_is_correct(record['dataset'], prediction, record['target'])
        score = float(correct or False)
        if record['dataset'] == 'hotpotqa':
            from shared_utils.eval.scoring import hotpot_scores
            row.update(hotpot_scores(prediction or '', record['target']))
            score = row['f1']
        if record['dataset'] == 'humaneval_plus':
            atomic(dest / 'code_score_input.json', {'task_id': record['metadata']['name'], 'solution': prediction or ''})
            with (dest / 'scorer.log').open('w') as log:
                subprocess.run([sys.executable, str(ROOT / 'shared_utils/eval/scripts/score_code_ready.py'), str(dest)],
                               stdout=log, stderr=subprocess.STDOUT, check=True, timeout=650)
            evalplus = read(dest / 'code_score.json')
            row['evalplus'] = evalplus
            correct, score = evalplus['correct'], float(evalplus['correct'])
        row.update(status='completed', raw_answer=raw, prediction=prediction, correct=correct, score=score,
                   metadata=result['metadata'], usage=usage, latency_seconds=time.monotonic() - start,
                   recovery_provenance=[str(p) for p in sorted(existing)])
        atomic(dest / 'metrics.json', row)
        atomic(final, row)
    except Exception as exc:
        row.update(status='error', error_type=type(exc).__name__, error=str(exc), latency_seconds=time.monotonic() - start)
        dest.mkdir(parents=True, exist_ok=True)
        atomic(dest / 'metrics.json', row)
        append(out / 'recovery_audit.jsonl', row)
        print('ATTEMPT_ERROR', method, record['dataset'], record['index'], str(exc), flush=True)
        raise
    append(out / 'events.jsonl', row)
    print('CASE', phase, method, record['dataset'], record['index'], 'score', row['score'],
          'calls', row['usage']['llm_calls'], 'seconds', round(row['latency_seconds'], 2), flush=True)
    return row


def train_all(frozen, out):
    for dataset in DATASETS:
        checkpoint = out / 'controllers' / (dataset + '.pt')
        if checkpoint.exists():
            continue
        parent = out / 'training' / dataset
        parent.mkdir(parents=True, exist_ok=True)
        dest = parent / f'attempt-{len(list(parent.glob("attempt-*")))+1:03d}'
        print('TRAIN_BEGIN', dataset, flush=True)
        result, _ = execute('masrouter', frozen[dataset][0], 'train', dest, out)
        atomic(parent / 'final.json', result)
        append(out / 'training_events.jsonl', {'dataset': dataset, 'checkpoint': str(checkpoint), 'sha256': sha(checkpoint)})


def audit(out, frozen, require_complete=False):
    from shared_utils.eval.run_logging import _percentile
    from shared_utils.eval.adapters.base import extract_prediction, prediction_is_correct
    records, errors, table1, table2 = [], [], [], []
    response_ids = set()
    for method in REPOS:
        selected = []
        scores = {}
        pooled = []
        implementation_hashes = set()
        for dataset in DATASETS:
            current = []
            for record in frozen[dataset]:
                path = out / 'eval' / method / dataset / str(record['index']) / 'final.json'
                if not path.exists():
                    continue
                row = read(path)
                if row['sample_id'] != record['sample_id'] or row['input_sha256'] != record['input_sha256']:
                    raise ValueError('Sample identity drift')
                dest = Path(row['attempt_directory'])
                request = read(dest / 'request.json')
                if (request['record']['input'] != record['input'] or request['record']['sample_id'] != record['sample_id'] or
                        request['record']['index'] != record['index'] or request['record']['dataset'] != dataset):
                    raise ValueError('Actual method payload does not match the frozen question')
                entry = 'masrouter_run_one.py' if method == 'masrouter' else 'prompt_run_one.py'
                implementation_hashes.add(request['source_versions'][entry])
                actual_usage = call_audit(dest, method, read(dest / 'response.json'))
                if row['usage'] != actual_usage:
                    raise ValueError('Saved metrics disagree with trace accounting')
                if method == 'masrouter' and sha(row['metadata']['checkpoint']) != row['metadata']['checkpoint_sha256']:
                    raise ValueError('MasRouter checkpoint changed')
                trace = rows(dest / 'llm_trace.jsonl')
                for call in trace:
                    identity = call.get('response_id')
                    if not identity or identity in response_ids:
                        raise ValueError('Missing or duplicate model response ID in final records')
                    response_ids.add(identity)
                for attempt in dest.parent.glob('attempt-*'):
                    previous_metrics = attempt / 'metrics.json'
                    if attempt != dest and previous_metrics.exists() and read(previous_metrics)['status'] == 'completed':
                        raise ValueError('A completed sample was retried; investigate potential outcome selection')
                call_times = [t['latency_ms'] for t in trace]
                if row['latency_seconds'] + 0.05 < sum(call_times) / 1000:
                    raise ValueError('E2E duration is smaller than the sequential call durations')
                pooled.extend(call_times)
                prediction = extract_prediction(dataset, row['raw_answer'])
                if prediction != row['prediction']:
                    raise ValueError('Stored prediction differs from shared answer extraction')
                if dataset == 'hotpotqa':
                    from shared_utils.eval.scoring import hotpot_scores
                    expected_score = hotpot_scores(prediction or '', record['target'])['f1']
                elif dataset == 'humaneval_plus':
                    saved_score = read(dest / 'code_score.json')
                    if saved_score.get('evalplus_version') != '0.3.1' or saved_score.get('dataset_version') != 'v0.1.10':
                        raise ValueError('EvalPlus scorer/data version differs from the original common protocol')
                    if bool(saved_score['correct']) != (saved_score['base_status'] == 'pass' and saved_score['plus_status'] == 'pass'):
                        raise ValueError('HumanEval+ correctness must require both base and plus tests to pass')
                    if saved_score != row['evalplus']:
                        raise ValueError('EvalPlus scoring receipt differs from saved metrics')
                    expected_score = float(saved_score['correct'])
                else:
                    expected_score = float(prediction_is_correct(dataset, prediction, record['target']) or False)
                if abs(expected_score - row['score']) > 1e-12 or row['status'] != 'completed':
                    raise ValueError('Final record score/status is inconsistent')
                current.append(row)
            scores[dataset] = sum(row['score'] for row in current) / 100 * 100 if len(current) == 100 else None
            selected.extend(current)
        records.extend(selected)
        if len(implementation_hashes) > 1:
            raise ValueError('Method implementation changed during formal evaluation: ' + method)
        complete = len(selected) == 600
        table1.append({'method': method, **scores, 'Avg.': sum(scores.values()) / 6 if complete else None,
                       'n_completed': len(selected)})
        table2.append({'method': method, 'Avg. Score': sum(row['score'] for row in selected) / 600 * 100 if complete else None,
                       **{label: sum(row['usage'][field] for row in selected) / 600 if complete else None
                          for label, field in [('InTok', 'input_tokens'), ('OutTok', 'output_tokens'),
                                               ('TotalTok', 'total_tokens'), ('Calls', 'llm_calls')]},
                       'Avg. E2E': sum(row['latency_seconds'] for row in selected) / 600 if complete else None,
                       'p50 Call Lat.': _percentile(pooled, 50) / 1000 if pooled else None,
                       'p95 Call Lat.': _percentile(pooled, 95) / 1000 if pooled else None,
                       'n_completed': len(selected), 'n_calls': len(pooled)})
    identities = {(r['method'], r['dataset'], r['sample_id']) for r in records}
    if len(identities) != len(records):
        raise ValueError('Duplicate final method/sample records')
    training_audit = {}
    for dataset in DATASETS:
        final_training = out / 'training' / dataset / 'final.json'
        if not final_training.exists():
            if require_complete:
                raise ValueError('Missing MasRouter training completion receipt: ' + dataset)
            continue
        receipt = read(final_training)['metadata']
        history = read(out / 'controllers' / (dataset + '.training.json'))['history']
        episodes = [case for update in history for case in update['cases']]
        training = receipt['training']
        if len(history) != 10 or len(episodes) != 40 or len({case['sample_id'] for case in episodes}) != 40:
            raise ValueError('MasRouter needs ten updates on forty distinct independent training examples')
        if not training['test_overlap_checked'] or not all(training['updated'].values()):
            raise ValueError('Missing independent-data or trained-controller evidence')
        if not all(case['sample_id'] in training['sample_ids'] for case in episodes):
            raise ValueError('Training episode was not drawn from the independent manifest')
        if sha(training['manifest']) != training['sha256'] or sha(receipt['checkpoint']) != receipt['sha256']:
            raise ValueError('Training manifest/checkpoint drift')
        training_audit[dataset] = {'updates': 10, 'distinct_examples': 40,
                                   'checkpoint_sha256': receipt['sha256'], 'controller_updates': training['updated']}
    report = {'completed': len(records), 'expected': 1800, 'unique_questions': len({(r['dataset'], r['sample_id']) for r in records}),
              'all_complete': len(records) == 1800, 'errors': errors, 'table1': table1, 'table2': table2,
              'table3': 'unchanged placeholders', 'latency_units': 'seconds', 'token_units': 'tokens per question',
              'masrouter_training': training_audit}
    atomic(out / 'audit.json', report)
    for name, data in [('table1', table1), ('table2', table2)]:
        with (out / (name + '.csv')).open('w') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    (out / 'final_records.jsonl').write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in records))
    print(json.dumps({'completed': len(records), 'expected': 1800, 'table1': table1}), flush=True)
    if require_complete and not report['all_complete']:
        raise ValueError('Experiment incomplete; do not fill manuscript yet')
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['init', 'train', 'preflight', 'run', 'audit'])
    parser.add_argument('--output', default=str(ROOT / 'outputs/additional_baselines_20261015'))
    parser.add_argument('--methods', nargs='+', choices=list(REPOS), default=list(REPOS))
    args = parser.parse_args()
    out = Path(args.output).resolve()
    frozen = initialize(out)
    if args.action == 'init':
        print('FROZEN_600_QUESTIONS', out)
        return
    if args.action in {'train', 'run'} and 'masrouter' in args.methods:
        train_all(frozen, out)
    if args.action in {'preflight', 'run'}:
        for method in args.methods:
            for dataset in DATASETS:
                evaluate(method, frozen[dataset][0], 'preflight', out)
    if args.action == 'run':
        for method in args.methods:
            for dataset in DATASETS:
                for record in frozen[dataset]:
                    evaluate(method, record, 'eval', out)
                audit(out, frozen)
    audit(out, frozen, require_complete=args.action == 'audit')
    if args.action == 'audit':
        from export_results import export
        export(out, out / 'manuscript_materials')


if __name__ == '__main__':
    main()
