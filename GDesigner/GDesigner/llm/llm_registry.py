from typing import Optional

from GDesigner.llm.llm import LLM


class LLMRegistry:
    registry = {}

    @classmethod
    def register(cls, name: str):
        def decorator(model_cls):
            cls.registry[name] = model_cls
            return model_cls
        return decorator
    
    @classmethod
    def keys(cls):
        return cls.registry.keys()

    @classmethod
    def get(cls, model_name: Optional[str] = None) -> LLM:
        if model_name is None or model_name=="":
            model_name = "config"

        if model_name == 'mock':
            model = cls.registry[model_name]()
        else: # any version of GPTChat like "gpt-4o"
            model = cls.registry['GPTChat'](model_name)

        return model
