import importlib.metadata

from .assistant import Assistant
from .config import Config
from .enhanced_typer import EnhancedTyperAssistant, register_assistant
from .local import OllamaAssistant
from .multi_agent import AgentSwarm
from .typer import TyperAssistant

__version__ = importlib.metadata.version(__name__)
__all__ = (
    "TyperAssistant",
    "Assistant",
    "register_assistant",
    "OllamaAssistant",
    "AgentSwarm",
    "Config",
    "EnhancedTyperAssistant",
)
