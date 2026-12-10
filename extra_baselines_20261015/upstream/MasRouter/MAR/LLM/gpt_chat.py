from MAR.LLM.llm import LLM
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
