from __future__ import annotations

import sys
from dataclasses import KW_ONLY, dataclass, field
from typing import Callable, Iterable, Optional, Type

import typer
from typer.main import get_command_from_info

from .assistant import Assistant, AssistantT
from .config import Config
from .local import OllamaAssistant
from .multi_agent import AgentSwarm
from .spec import FunctionSpec, ParameterSpec
from .typer import TyperAssistant, typerfunc as _typerfunc


@dataclass
class EnhancedTyperAssistant(TyperAssistant):
    """Enhanced TyperAssistant with local model support."""

    _: KW_ONLY
    use_local_model: bool = False
    model: Optional[str] = None
    ollama_host: Optional[str] = None

    def __post_init__(self):
        super().__post_init__()
        if self.use_local_model:
            config = Config.load()
            self.model = self.model or config.default_model
            self.ollama_host = self.ollama_host or config.ollama_host

    @classmethod
    def from_id_with_app(
        cls,
        assistant_id: str,
        app: typer.Typer,
        client=None,
        use_local_model: bool = False,
        model: Optional[str] = None,
        ollama_host: Optional[str] = None,
    ) -> EnhancedTyperAssistant:
        if use_local_model:
            return EnhancedTyperAssistant(
                app=app,
                use_local_model=True,
                model=model,
                ollama_host=ollama_host,
            )
        return super().from_id_with_app(assistant_id, app, client)


def register_assistant(
    app: typer.Typer,
    command_name: str = "ask",
    client=None,
    client_factory: Optional[Callable[[], None]] = None,
) -> None:
    """Create a command for the typer application that queries an automatically generated assistant.

    This enhanced version adds support for additional options via environment variables:
    - LOCAL_MODEL: Use local Ollama model instead of OpenAI API
    - PARALLEL_EXECUTION: Enable parallel execution for multi-agent scenarios
    - MODEL_NAME: Model name to use (for local mode)
    - MAX_WORKERS: Maximum number of workers for parallel execution
    """
    if client is not None and client_factory is not None:
        raise ValueError("Cannot specify both client and client_factory")

    config = Config.load()

    def _ask_command(
        query: str,
        no_use_commands: bool = typer.Option(
            False,
            "--no-use-commands",
            is_flag=True,
        ),
        confirm_commands: bool = typer.Option(
            False,
            "--confirm-commands",
            is_flag=True,
        ),
        replace_assistant: bool = typer.Option(
            False,
            "--replace-assistant",
            is_flag=True,
        ),
    ):
        """Ask an assistant for help, optionally using other commands from this application."""
        use_commands = not no_use_commands

        # Check environment variables for enhanced options
        import os
        local_model = os.getenv("LOCAL_MODEL", "").lower() in ("true", "1", "yes")
        parallel = os.getenv("PARALLEL_EXECUTION", "").lower() in ("true", "1", "yes")
        model = os.getenv("MODEL_NAME") or config.default_model
        max_workers = int(os.getenv("MAX_WORKERS", config.max_workers))

        if local_model:
            assistant = EnhancedTyperAssistant(
                app=app,
                replace=replace_assistant,
                use_local_model=True,
                model=model,
                ollama_host=config.ollama_host,
            )
        else:
            if client_factory is not None:
                _client = client_factory()
            elif client is None:
                from openai import OpenAI
                _client = OpenAI()
            else:
                _client = client

            assistant = EnhancedTyperAssistant(
                app=app,
                replace=replace_assistant,
                client=_client,
            )

        if parallel:
            with AgentSwarm([assistant], max_workers=max_workers) as swarm:
                responses = swarm.ask_all(query, use_commands=use_commands, confirm_commands=confirm_commands)
                print(responses[list(responses.keys())[0]])
        else:
            print(assistant.ask(query, use_commands=use_commands, confirm_commands=confirm_commands))

    # Add the command - use the same pattern as the fixed typer.py
    app.command(command_name, context_settings={"obj": {"omit_from_assistant": True}})(_ask_command)


# Aliases for backward compatibility
create_enhanced_register_assistant = register_assistant
register_assistant_with_options = register_assistant
