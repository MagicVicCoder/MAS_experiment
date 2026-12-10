"""Structural checks only. This file never produces a paper result."""
import json
import os
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(HERE / 'upstream/MasRouter')]
os.environ.update(CUDA_VISIBLE_DEVICES='', EXTRA_SENTENCE_ENCODER=str(ROOT.parent / 'models/all-MiniLM-L6-v2'))
import extra_runtime
import prompt_run_one
from safe_tools import run_python


class FakeClient:
    def __init__(self, *args):
        self.calls = []
        self.text = 'Final answer: A'
        self.client = types.SimpleNamespace(config=types.SimpleNamespace(model='MOCK_ONLY'))

    def generate(self, messages, stage='mock'):
        result = self.text
        self.calls.append({'messages': messages, 'stage': stage, 'response': result})
        return result


fake = FakeClient()
prompt_run_one.AuditedClient = lambda *args: fake
request = {'record': {'dataset': 'mmlu', 'input': {'task': 'Mock question'}, 'index': 0},
           'llm_config': 'MOCK_ONLY', 'agent_nums': 4, 'num_rounds': 3}
php = prompt_run_one.php(request, HERE / 'upstream/PHP')
assert len(fake.calls) == 2
assert 'Hint: The answer is near to A' in fake.calls[1]['messages'][1]['content']
assert len(php['metadata']['hint_chain']) == 2
fake.calls.clear()
debate = prompt_run_one.debate(request)
assert len(fake.calls) == 13
assert all('Other participants:' not in row['messages'][1]['content'] for row in fake.calls[:4])
assert all('Other participants:' in row['messages'][1]['content'] for row in fake.calls[4:12])
assert fake.calls[-1]['stage'] == 'debate_final_judge'
assert run_python('assert 2 + 2 == 4')['passed']
assert not run_python('open("/data/secret")')['passed']
extra_runtime.ACTIVE_CLIENT = fake
from masrouter_run_one import create_router, forward, set_seed
import torch
set_seed(42)
os.chdir(HERE / 'upstream/MasRouter')
router = create_router()
output, _ = forward(router, request['record'], HERE / 'upstream/MasRouter', 42)
assert router.last_routes[0]['selected_models']
assert set(router.last_routes[0]['selected_models']) == {'Qwen/Qwen2.5-32B-Instruct'}
loss = -output[2].mean() + 0.001 * output[4]
loss.backward()
for prefix in ['collab_determiner.', 'role_allocation.']:
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for n, p in router.named_parameters() if n.startswith(prefix))
responses = {'mmlu': 'Final answer: A', 'mmlu_pro': 'Final answer: J', 'gsm8k': 'Final answer: 42',
             'math500': r'The answer is \boxed{42}.', 'hotpotqa': 'Final answer: Paris',
             'humaneval_plus': '```python\ndef identity(x):\n    return x\n```'}
for dataset, text in responses.items():
    fake.text = text
    request['record']['dataset'] = dataset
    request['record']['input']['task'] = ('def identity(x):\n    """Return x.\n    >>> identity(3)\n    3\n    """'
                                                if dataset == 'humaneval_plus' else 'Mock task: provide the requested answer.')
    fake.calls.clear()
    answer = prompt_run_one.php(request, HERE / 'upstream/PHP')
    assert len(fake.calls) == 2 and len(answer['metadata']['hint_chain']) == 2
    fake.calls.clear()
    prompt_run_one.debate(request)
    assert len(fake.calls) == 13
    with torch.no_grad():
        forward(router, request['record'], HERE / 'upstream/MasRouter', 42)
    assert 1 <= len(router.last_routes[0]['selected_roles']) <= 4
modes = set()
request['record']['dataset'] = 'mmlu'
request['record']['input']['task'] = 'Mock task: choose an option.'
fake.text = 'Final answer: A'
for seed in range(40):
    with torch.no_grad():
        forward(router, request['record'], HERE / 'upstream/MasRouter', seed)
    modes.add(router.last_routes[0]['selected_mode'])
    if len(modes) == 6:
        break
assert modes == {'IO', 'CoT', 'Chain', 'FullConnected', 'Debate', 'Reflection'}
print(json.dumps({'mock_only': True, 'checks': ['PHP hint + early stop', '13-call debate + judge',
                 'sandbox isolation', 'native MasRouter mode + roles + Qwen + gradient flow',
                 'all six benchmark paths', 'all six native collaboration modes'],
                  'native_route': router.last_routes[0]}))
