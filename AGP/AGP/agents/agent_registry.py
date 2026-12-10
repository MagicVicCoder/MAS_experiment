from typing import Any, Type


class AgentRegistry:
    registry = {}

    @classmethod
    def register(cls, name: str):
        def decorator(agent_cls):
            cls.registry[name] = agent_cls
            return agent_cls
        return decorator
    
    @classmethod
    def keys(cls):
        return cls.registry.keys()

    @classmethod
    def get(cls, name: str, *args, **kwargs) -> Any:
        return cls.registry[name](*args, **kwargs)

    @classmethod
    def get_class(cls, name: str) -> Type:
        return cls.registry[name]
