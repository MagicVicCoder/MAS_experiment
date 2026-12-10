"""Audited, explicitly configured LLM calls for the three adapted baselines."""
import json
import os
import time
from pathlib import Path


def append(path, value):
    if not path:
        return
    with open(path, 'a', encoding='utf-8') as file:
        file.write(json.dumps(value, ensure_ascii=False, default=str) + '\n')
        file.flush()
        os.fsync(file.fileno())


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str))
    os.replace(temporary, path)


def answer_format(dataset):
    if dataset in {'mmlu', 'mmlu_pro'}:
        labels = 'A-D' if dataset == 'mmlu' else 'A-J'
        return f'Finish with exactly Final answer: <one option letter {labels}>.'
    if dataset == 'gsm8k':
        return 'Finish with Final answer: <the numeric answer>. Do not append any other numbers.'
    if dataset == 'math500':
        return r'Finish with the final mathematical answer in \boxed{...}.'
    if dataset == 'hotpotqa':
        return 'Finish with Final answer: <a short answer to the question>, on its own last line.'
    return 'Return the complete Python function implementation, preserving the required function name and signature, in a single ```python code block. Do not use evaluation tests.'


class AuditedClient:
    def __init__(self, config):
        from shared_utils.llm import LLMClient
        self.client = LLMClient.from_config(config)
        self.calls = []

    def generate(self, messages, stage='generation'):
        before = time.monotonic()
        response = self.client.generate(messages)
        row = {'stage': stage, 'messages': messages, 'response': response.text,
               'model': response.model, 'usage': response.usage,
               'finish_reason': response.finish_reason,
               'latency_seconds': time.monotonic() - before}
        self.calls.append(row)
        append(os.environ.get('EXTRA_DIALOGUE_JSONL'), row)
        return response.text


ACTIVE_CLIENT = None


def active_client():
    global ACTIVE_CLIENT
    if ACTIVE_CLIENT is None:
        ACTIVE_CLIENT = AuditedClient(os.environ['EXTRA_LLM_CONFIG'])
    return ACTIVE_CLIENT
