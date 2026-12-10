"""Single-case PHP / four-agent debate; subprocess interface, no global scoring."""
import argparse
import json
import os
import sys
from pathlib import Path

from extra_runtime import AuditedClient, answer_format, atomic


def php(request, repo):
    from shared_utils.eval.adapters.base import extract_prediction
    record = request['record']
    dataset, task = record['dataset'], record['input']['task']
    client = AuditedClient(request['llm_config'])
    files = None
    if dataset == 'gsm8k':
        files = ['prompt/cot/cot_base_gsm8k.txt', 'prompt/cot/cot_PHP_gsm8k.txt']
    elif dataset == 'math500':
        files = ['prompt/complex/complex_math_base.txt', 'prompt/complex/complex_math_php.txt']
    prompts = [(repo / p).read_text().strip() for p in files] if files else ['', '']
    answers, history = [], []
    final = ''
    for round_index in range(request['num_rounds']):
        question = task
        if answers:
            question += ' (Hint: The answer is near to {}).'.format(', '.join(answers))
        prompt = prompts[bool(round_index)]
        text = prompt + '\n\nQ: ' + question + '\nA:'
        final = client.generate([
            {'role': 'system', 'content': 'Follow the given examples and answer the question. ' + answer_format(dataset)},
            {'role': 'user', 'content': text},
        ], f'php_round_{round_index}')
        prediction = extract_prediction(dataset, final)
        hint = prediction if prediction is not None else final
        answers.append(hint)
        history.append({'round': round_index, 'hint_inputs': answers[:-1].copy(),
                        'response': final, 'extracted_answer': prediction})
        # The official stopping rule is two consecutive equal extracted answers.
        if len(answers) >= 2 and prediction is not None and answers[-1] == answers[-2]:
            break
    return {'raw_answer': final, 'metadata': {'adapted_implementation': True,
            'upstream': 'chuanyang-Zheng/Progressive-Hint', 'hint_chain': history,
            'prompt_files': files, 'prompt_extension': files is None,
            'actual_agent_nums': 1, 'max_candidate_agents': 4,
            'actual_rounds': len(history), 'max_rounds': request['num_rounds'],
            'early_stop_equal_answers': 2}}


def debate(request):
    record = request['record']
    dataset, task = record['dataset'], record['input']['task']
    client = AuditedClient(request['llm_config'])
    roles = ['independent solver', 'critical verifier', 'alternative-solution analyst', 'assumption checker']
    rounds, previous = [], []
    for round_index in range(request['num_rounds']):
        current = []
        for agent in range(request['agent_nums']):
            role = roles[agent]
            system = f'You are expert debate participant {agent + 1}, an {role}. Independently solve the task and support your answer with evidence. Maintain an evidence-based analysis and critically evaluate counterarguments. Keep the entire response within 100 words, including the final answer; select only the most impactful reasoning. '
            user = task
            if previous:
                peer_text = '\n\n'.join(f'Participant {j+1}:\n{a}' for j, a in enumerate(previous) if j != agent)
                if round_index == 1:
                    system += 'Identify the biggest flaws in the competing arguments and critique them using relevant evidence. '
                else:
                    system += 'Address the critiques of your argument and construct counterarguments using relevant evidence. '
                system += 'Revise your answer when the evidence warrants it. '
                user += '\n\nYour previous answer:\n' + previous[agent] + '\n\nOther participants:\n' + peer_text
            system += answer_format(dataset)
            current.append(client.generate([{'role': 'system', 'content': system},
                                            {'role': 'user', 'content': user}],
                                           f'debate_round_{round_index}_agent_{agent}'))
        rounds.append({'round': round_index, 'participants': current})
        previous = current
    transcript = '\n\n'.join(f'Participant {i+1}:\n{a}' for i, a in enumerate(previous))
    final = client.generate([
        {'role': 'system', 'content': 'You are an expert neutral judge. Determine the correct answer based on the evidence presented. Consider the strengths and weaknesses of each argument; do not decide based on confidence or majority alone. Keep the entire response within 100 words, including the final answer. ' + answer_format(dataset)},
        {'role': 'user', 'content': task + '\n\nFinal debate arguments:\n' + transcript},
    ], 'debate_final_judge')
    return {'raw_answer': final, 'metadata': {'adapted_implementation': True,
            'upstream': 'ucl-dark/llm_debate', 'protocol_note': 'Four independent candidate answers, two critique/rebuttal rounds, same-Qwen neutral judge; extends the original two-expert QuALITY setting.',
            'agent_roles': roles, 'actual_agent_nums': request['agent_nums'],
            'argument_word_limit': 100, 'prompt_version': 'adapted-v2-official-argument-budget',
            'official_prompt_sources': ['core/config/experiment/debaters/v1.yaml', 'core/config/experiment/judge/debate/default.yaml'],
            'rounds': rounds, 'judge_output': final, 'judge_model': client.client.config.model}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--repo-root', required=True)
    parser.add_argument('--experiments-root', required=True)
    args = parser.parse_args()
    sys.path.insert(0, args.experiments_root)
    request = json.loads(Path(args.input).read_text())
    result = php(request, Path(args.repo_root)) if request['method'] == 'php' else debate(request)
    atomic(args.output, result)


if __name__ == '__main__':
    main()
