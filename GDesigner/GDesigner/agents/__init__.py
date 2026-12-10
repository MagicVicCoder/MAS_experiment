"""Agent package.

Agent modules are imported explicitly by entrypoints before graph construction.
Keeping this package initializer light avoids pulling optional dependencies
such as wikipedia/search tools when they are not needed.
"""

from GDesigner.agents.agent_registry import AgentRegistry

__all__ = ["AgentRegistry"]
