"""Collect code, environment, prompt, data and scorer receipts without changing them."""
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

from extra_runtime import atomic
from run_suite import HERE, ROOT, REPOS, COMMITS, sha, read

OUT = ROOT / 'outputs/additional_baselines_20261015'
frozen = read(OUT / 'frozen_records.json')
norm = lambda text: ' '.join(text.lower().split())
overlaps = []
for relative in ['prompt/cot/cot_base_gsm8k.txt', 'prompt/cot/cot_PHP_gsm8k.txt',
                 'prompt/complex/complex_math_base.txt', 'prompt/complex/complex_math_php.txt']:
    path = HERE / 'upstream/PHP' / relative
    for question in re.findall(r'(?:^|\n)(?:Q|Question): (.*?)(?=\nA:)', path.read_text(), re.S):
        question = norm(question).split(' (hint:')[0]
        for dataset, records in frozen.items():
            for record in records:
                if len(question) > 30 and question in norm(record['input']['task']):
                    overlaps.append({'prompt': relative, 'dataset': dataset, 'index': record['index']})
if overlaps:
    raise ValueError('Official PHP demonstration overlaps with frozen test questions: ' + str(overlaps))
atomic(OUT / 'php_demo_overlap_audit.json', {'overlaps': overlaps, 'questions_checked': 600})
shared_paths = [ROOT / 'shared_utils/llm' / name for name in ['client.py', 'config.py', 'types.py', 'http.py']]
shared_paths += [ROOT / 'shared_utils/eval/adapters/base.py', ROOT / 'shared_utils/eval/scoring.py',
                 ROOT / 'shared_utils/eval/math_scoring.py', ROOT / 'shared_utils/eval/train_controller.py',
                 ROOT / 'shared_utils/eval/datasets/loader.py', ROOT / 'shared_utils/eval/scripts/score_code_ready.py',
                 ROOT / 'shared_utils/eval/scripts/evalplus_worker.py',
                 ROOT / 'outputs/ready_20260915/data/HumanEvalPlus-v0.1.10.jsonl.gz']
shared_versions = {str(path.relative_to(ROOT)): sha(path) for path in shared_paths}
if (OUT / 'frozen_shared_versions.json').exists() and read(OUT / 'frozen_shared_versions.json') != shared_versions:
    raise ValueError('Shared framework changed since the experiment was frozen')
atomic(OUT / 'frozen_shared_versions.json', shared_versions)
versions = {'upstream_commits': COMMITS, 'implementation': 'adapted',
            'controller_training': {'iterations': 10, 'batch_size': 4, 'episodes_per_benchmark': 40,
                                    'training_and_failed_attempt_costs_excluded_from_table2': True},
            'files': {}, 'environments': {},
            'prompt_sources': {'php': ['chuanyang-Zheng/Progressive-Hint official GSM8K CoT and MATH complex prompts',
                                       'Generic task extension for other four benchmarks, same literal hint form'],
                              'llm_debate': ['ucl-dark/llm_debate expert judge evidence-based evaluation instructions',
                                             'Four participants and three rounds use task-general adapter prompts; no story-only quote-verification claims'],
                              'masrouter': ['Official native collaboration profiles and role JSONs',
                                            'Final answer formatting adapted to unchanged shared scorer']}}
for path in HERE.rglob('*'):
    if not path.is_file() or any(part in {'.git', '.conda_env', '__pycache__', '.adaptation_originals'} for part in path.parts):
        continue
    if path.suffix in {'.py', '.yaml', '.yml', '.json'} or '/prompt/' in str(path):
        versions['files'][str(path.relative_to(HERE))] = sha(path)
for method, name in REPOS.items():
    python = HERE / 'upstream' / name / '.conda_env/bin/python'
    output = subprocess.check_output([str(python), '-m', 'pip', 'freeze', '--all'], text=True)
    (OUT / (method + '_environment.txt')).write_text(output)
    versions['environments'][method] = {'python': str(python),
                                       'packages_sha256': sha(OUT / (method + '_environment.txt'))}
scorer_python = ROOT / 'outputs/ready_20260915/scorer_env/bin/python'
scorer_packages = subprocess.check_output([str(scorer_python), '-m', 'pip', 'freeze', '--all'], text=True)
(OUT / 'scorer_environment.txt').write_text(scorer_packages)
versions['environments']['scorer'] = {'python': str(scorer_python),
                                    'packages_sha256': sha(OUT / 'scorer_environment.txt')}
encoder = ROOT.parent / 'models/all-MiniLM-L6-v2'
versions['frozen_sentence_encoder'] = {'path': str(encoder),
    'files': {str(path.relative_to(encoder)): sha(path) for path in encoder.rglob('*') if path.is_file()}}
if (OUT / 'method_versions.json').exists():
    atomic(OUT / 'versions_history' / f'method_versions_{time.time_ns()}.json', read(OUT / 'method_versions.json'))
atomic(OUT / 'method_versions.json', versions)
print(json.dumps({'code_and_prompt_files': len(versions['files']), 'demo_overlap': 0, 'environments': list(REPOS)}))
