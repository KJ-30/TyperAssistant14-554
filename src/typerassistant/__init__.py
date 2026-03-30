import importlib.metadata

from .assistant import Assistant
from .typer import TyperAssistant, register_assistant

__version__ = importlib.metadata.version(__name__)
__all__ = ("TyperAssistant", "Assistant", "register_assistant")


def __getattr__(name: str):
    """Lazy loading of optional modules."""
    if name == "OllamaAssistant":
        from .local import OllamaAssistant
        return OllamaAssistant
    elif name == "AgentSwarm":
        from .multi_agent import AgentSwarm
        return AgentSwarm
    elif name == "load_config":
        from .config import load_config
        return load_config
    elif name == "register_assistant_with_options":
        from .cli import register_assistant_with_options
        return register_assistant_with_options
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
