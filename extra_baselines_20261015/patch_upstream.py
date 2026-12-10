"""Apply reviewable environment-only adaptations to a new MasRouter checkout."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('repo')
    args = parser.parse_args()
    repo = Path(args.repo).resolve()
    changes = []

    def replace_file(relative, content):
        path = repo / relative
        old = path.read_text()
        if old == content:
            return
        backup = repo / '.adaptation_originals' / relative
        backup.parent.mkdir(parents=True, exist_ok=True)
        if not backup.exists():
            backup.write_text(old)
        path.write_text(content)
        changes.append({'path': relative, 'before_sha256': hashlib.sha256(old.encode()).hexdigest(),
                        'after_sha256': hashlib.sha256(content.encode()).hexdigest()})

    replace_file('MAR/LLM/gpt_chat.py', '''from MAR.LLM.llm import LLM
from MAR.LLM.llm_registry import LLMRegistry
from extra_runtime import active_client

@LLMRegistry.register('ALLChat')
class ALLChat(LLM):
    def __init__(self, model_name):
        self.model_name = model_name
    def gen(self, messages, **kwargs):
        if isinstance(messages, str): messages = [{'role': 'user', 'content': messages}]
        return active_client().generate(messages, 'masrouter_native_node')
    async def agen(self, messages, **kwargs):
        return self.gen(messages, **kwargs)

GPTChat = ALLChat
''')
    replace_file('MAR/Tools/coding/python_executor.py',
                 'from safe_tools import PyExecutor, execute_code_get_return\n')
    path = 'MAR/LLM/llm_embedding.py'
    old = (repo / path).read_text()
    replace_file(path, 'import os\n' + old.replace("'sentence-transformers/all-MiniLM-L6-v2'",
                       "os.environ['EXTRA_SENTENCE_ENCODER']"))
    path = 'MAR/Utils/utils.py'
    old = (repo / path).read_text().replace('import matplotlib.pyplot as plt', '').replace('import seaborn as sns', '')
    # Plotting is not used in experiments; dependencies stay local to those functions.
    old = old.replace('    embedding_np = embedding.detach()',
                      '    import matplotlib.pyplot as plt\n    import seaborn as sns\n    embedding_np = embedding.detach()')
    old = old.replace('    embeddings_np = embeddings.detach()',
                      '    import matplotlib.pyplot as plt\n    import seaborn as sns\n    embeddings_np = embeddings.detach()')
    replace_file(path, old)
    path = 'MAR/Prompts/post_process.py'
    old = (repo / path).read_text()
    old = old.replace('from langchain_community.tools import WikipediaQueryRun', '').replace(
        'from langchain_community.utilities import WikipediaAPIWrapper', '')
    # Wiki role excluded in the controller pool; fail closed if accidentally invoked.
    start, end = old.index('def wiki('), old.index('def search(')
    old = old[:start] + 'def wiki(*args, **kwargs):\n    raise RuntimeError("External retrieval is outside this shared protocol")\n\n' + old[end:]
    replace_file(path, old)
    path = 'MAR/MasRouter/mas_router.py'
    old = (repo / path).read_text().replace('os.listdir(path)', 'sorted(os.listdir(path))').replace(
        'os.listdir(task_path)', 'sorted(os.listdir(task_path))')
    old = old.replace("                        task_role_database[task].append(role_profile)",
                      "                        if role_profile.get('PostProcess') in {'Wiki', 'Search'}: continue\n                        task_role_database[task].append(role_profile)")
    old = old.replace('        final_result = []', '        self.last_routes = []\n        final_result = []')
    old = old.replace("            role_names = [role['Name'] for role in roles]",
                      "            role_names = [role['Name'] for role in roles]\n            self.last_routes.append({'selected_mode': collab['Name'], 'selected_roles': role_names, 'selected_models': llm_names, 'num_rounds': kwargs['num_rounds']})")
    replace_file(path, old)
    # Surface infrastructure failure rather than silently emitting a partial graph answer.
    path = 'MAR/Graph/graph.py'
    old = (repo / path).read_text()
    old = old.replace('                    except Exception as e:\n', '                    except Exception as e:\n                        raise\n')
    replace_file(path, old)
    for dataset in ['mmlu', 'mmlu_pro', 'gsm8k', 'math500', 'hotpotqa', 'humaneval_plus']:
        from extra_runtime import answer_format
        source = 'humaneval' if dataset == 'humaneval_plus' else ('gsm8k' if dataset in {'gsm8k', 'math500'} else 'mmlu')
        original = repo / f'MAR/Roles/FinalNode/{source}.json'
        profile = json.loads(original.read_text())
        profile['user'] = answer_format(dataset)
        dest = repo / f'MAR/Roles/FinalNode/adapted_{dataset}.json'
        dest.write_text(json.dumps(profile, indent=2))
    (repo / 'adaptation_patch.json').write_text(json.dumps(changes, indent=2))
    print(json.dumps({'patched_files': len(changes), 'repository': str(repo)}))


if __name__ == '__main__':
    main()
