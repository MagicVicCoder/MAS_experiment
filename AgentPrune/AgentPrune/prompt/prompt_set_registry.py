from typing import Type

from AgentPrune.prompt.prompt_set import PromptSet

class PromptSetRegistry:
    registry = {}

    @classmethod
    def register(cls, name: str):
        def decorator(prompt_set_cls):
            cls.registry[name] = prompt_set_cls
            return prompt_set_cls
        return decorator
    
    @classmethod
    def keys(cls):
        return cls.registry.keys()

    @classmethod
    def get(cls, name: str, *args, **kwargs) -> PromptSet:
        return cls.registry[name](*args, **kwargs)

    @classmethod
    def get_class(cls, name: str) -> Type:
        return cls.registry[name]
