from typing import Any, Dict, List, Union
import itertools
import re
import string

from AgentPrune.prompt.common import get_combine_materials
from AgentPrune.prompt.prompt_set import PromptSet
from AgentPrune.prompt.prompt_set_registry import PromptSetRegistry


roles = itertools.cycle([
    "Knowlegable Expert",
    "Critic",
    "Historian",
    "Lawyer",
    "Economist",
    "Programmer",
])

ROLE_DESCRIPTION = {
    "Normal": "You answer open-domain questions using the supplied context.",
    "Knowlegable Expert": "You are a knowledgeable expert in open-domain question answering.",
    "Critic": "You are an excellent critic who checks whether an answer is supported by the context.",
    "Historian": "You reason carefully about people, places, events, and dates.",
    "Lawyer": "You are good at precise reading and resolving comparison questions.",
    "Economist": "You are good at extracting factual relationships from text.",
    "Programmer": "You are good at structured reasoning over long text.",
}

ROLE_CONNECTION = [
    ("Knowlegable Expert", "Critic"),
    ("Historian", "Knowlegable Expert"),
    ("Lawyer", "Critic"),
    ("Economist", "Knowlegable Expert"),
    ("Programmer", "Critic"),
    ("Critic", "Knowlegable Expert"),
]


@PromptSetRegistry.register("hotpotqa")
class HotpotQAPromptSet(PromptSet):
    @staticmethod
    def get_role():
        return next(roles)

    @staticmethod
    def get_role_connection():
        return ROLE_CONNECTION

    @staticmethod
    def get_description(role):
        return ROLE_DESCRIPTION.get(role, ROLE_DESCRIPTION["Normal"])

    @staticmethod
    def get_constraint(role="Knowlegable Expert", use_cot=False):
        base_desc = ROLE_DESCRIPTION.get(role, ROLE_DESCRIPTION["Normal"])
        reasoning = "Briefly reason from the provided context, then" if use_cot else "Then"
        return f"""{base_desc}
I will ask you a HotpotQA question with supporting context.
Use only the provided context. {reasoning} give the final answer.
Answer the question directly. For yes/no comparison questions, the final answer must be yes or no.
The final line must be the answer only, with no explanation or punctuation.
"""

    @staticmethod
    def get_analyze_constraint(role):
        return HotpotQAPromptSet.get_constraint(role, use_cot=True)

    @staticmethod
    def get_decision_role():
        return "You are the final decision-maker for open-domain question answering"

    @staticmethod
    def get_decision_constraint():
        return """Choose the answer best supported by the task context and other agents' outputs.
Answer the question directly. For yes/no comparison questions, reply yes or no.
Reply with only the final answer, with no explanation or punctuation."""

    @staticmethod
    def get_direct_constraint(use_cot=False):
        return HotpotQAPromptSet.get_constraint("Normal", use_cot)

    @staticmethod
    def get_format():
        return NotImplementedError

    @staticmethod
    def get_answer_prompt(question):
        return f"{question}"

    @staticmethod
    def get_adversarial_answer_prompt(question):
        user_answer = question["wrong_answer"]
        task = question["task"]
        return f"""Question: {task}
User answer: {user_answer}
Argue for the user answer, then put only that answer on the final line."""

    @staticmethod
    def get_query_prompt(question):
        raise NotImplementedError

    @staticmethod
    def get_file_analysis_prompt(query, file):
        raise NotImplementedError

    @staticmethod
    def get_websearch_prompt(query):
        raise NotImplementedError

    @staticmethod
    def get_distill_websearch_prompt(query, results):
        raise NotImplementedError

    @staticmethod
    def get_reflect_prompt(question, answer):
        raise NotImplementedError

    @staticmethod
    def get_combine_materials(materials: Dict[str, Any]) -> str:
        return get_combine_materials(materials)

    @staticmethod
    def get_decision_few_shot():
        return ""

    def postprocess_answer(self, answer: Union[str, List[str]]) -> str:
        if isinstance(answer, list):
            answer = answer[0] if answer else ""
        if not isinstance(answer, str):
            raise Exception("Expected string")
        lines = [line.strip() for line in answer.splitlines() if line.strip()]
        text = lines[-1] if lines else answer.strip()
        text = re.sub(
            r"^(?:the\s+)?(?:final\s+)?answer\s*(?:is|:)\s*",
            "",
            text,
            flags=re.IGNORECASE,
        )
        return text.strip().strip(string.punctuation).strip()
