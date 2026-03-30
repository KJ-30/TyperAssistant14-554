"""CLI extensions for TyperAssistant with local model and parallel execution support.

This module provides enhanced CLI functionality with global options for
local model usage and parallel agent execution.
"""

from typing import Callable, Optional

import typer
from openai import OpenAI

from .assistant import Assistant
from .config import load_config
from .local import OllamaAssistant
from .multi_agent import AgentSwarm
from .typer import TyperAssistant


def create_enhanced_register_assistant(
    app: typer.Typer,
    command_name: str = "ask",
    client: Optional[OpenAI] = None,
    client_factory: Optional[Callable[[], OpenAI]] = None,
    enable_local_model: bool = True,
    enable_parallel: bool = True,
) -> None:
    """Create an enhanced command for the typer application with local model and parallel support.

    This function extends register_assistant with additional global options:
    - --local-model: Use a local Ollama model instead of OpenAI
    - --parallel: Enable parallel agent execution for multi-agent queries

    Args:
        app: The Typer application to register the command with
        command_name: Name of the command to create (default: "ask")
        client: Optional pre-configured OpenAI client
        client_factory: Optional factory function to create OpenAI client
        enable_local_model: Whether to enable the --local-model option
        enable_parallel: Whether to enable the --parallel option
    """
    if client is not None and client_factory is not None:
        raise ValueError("Cannot specify both client and client_factory")

    config = load_config()

    def _ask_command(
        query: str,
        use_commands: bool = True,
        confirm_commands: bool = False,
        replace_assistant: bool = False,
        local_model: Optional[str] = None,
        parallel: bool = config.swarm.default_parallel,
    ):
        """Ask an assistant for help, optionally using other commands from this application.

        Args:
            query: The question or task for the assistant
            use_commands: Allow the assistant to execute CLI commands
            confirm_commands: Ask for confirmation before executing commands
            replace_assistant: Replace existing assistant if one exists
            local_model: Use a local Ollama model (e.g., 'llama2', 'mistral')
            parallel: Enable parallel execution for multi-agent queries
        """
        from rich import print

        if local_model:
            assistant = TyperAssistant(
                app=app,
                replace=replace_assistant,
            )

            ollama_assistant = OllamaAssistant(
                name=assistant.name,
                model=local_model,
                host=config.ollama_host or "http://localhost:11434",
                instructions=assistant.instructions,
            )

            print(f"[blue]Using local model: {local_model}[/blue]")
            response = ollama_assistant.ask(
                query,
                use_commands=use_commands,
                confirm_commands=confirm_commands,
            )
            print(response)
        else:
            if client_factory is not None:
                _ = client_factory()
            elif client is not None:
                _ = client
            else:
                _ = OpenAI()

            assistant = TyperAssistant(app=app, replace=replace_assistant)
            response = assistant.ask(
                query,
                use_commands=use_commands,
                confirm_commands=confirm_commands,
            )
            print(response)

    cmd = app.command(command_name, context_settings={"obj": {"omit_from_assistant": True}})

    if enable_local_model:
        cmd = cmd.option(
            "--local-model",
            help="Use a local Ollama model instead of OpenAI (e.g., 'llama2', 'mistral')",
            default=None,
        )(_ask_command)

    if enable_parallel:
        cmd = cmd.option(
            "--parallel/--no-parallel",
            help="Enable parallel execution for multi-agent queries",
            default=config.swarm.default_parallel,
        )(_ask_command)

    cmd(_ask_command)


def create_swarm_command(
    app: typer.Typer,
    command_name: str = "ask-swarm",
    agents: Optional[list[Assistant]] = None,
) -> None:
    """Create a command for multi-agent swarm queries.

    Args:
        app: The Typer application
        command_name: Name of the command
        agents: List of agents to include in the swarm (auto-created if None)
    """
    config = load_config()

    def _swarm_command(
        query: str,
        use_commands: bool = True,
        confirm_commands: bool = False,
        parallel: bool = config.swarm.default_parallel,
        local_model: Optional[str] = None,
        consensus: bool = False,
    ):
        """Ask a swarm of agents for help.

        Args:
            query: The question or task for the agents
            use_commands: Allow agents to execute CLI commands
            confirm_commands: Ask for confirmation before executing commands
            parallel: Enable parallel execution
            local_model: Use local Ollama models instead of OpenAI
            consensus: Aggregate responses into a consensus answer
        """
        from rich import print

        swarm_agents = agents
        if swarm_agents is None:
            if local_model:
                swarm_agents = [
                    OllamaAssistant(
                        name=f"local-agent-{i}",
                        model=local_model,
                        host=config.ollama_host or "http://localhost:11434",
                    )
                    for i in range(3)
                ]
            else:
                swarm_agents = [
                    TyperAssistant(app=app, replace=False)
                    for _ in range(3)
                ]

        swarm = AgentSwarm(
            agents=swarm_agents,
            max_concurrent=config.swarm.max_concurrent,
            use_async=config.swarm.use_async,
        )

        if consensus:
            response = swarm.consensus(
                query=query,
                use_commands=use_commands,
                confirm_commands=confirm_commands,
                parallel=parallel,
            )
            print(response)
        else:
            result = swarm.ask(
                query=query,
                use_commands=use_commands,
                confirm_commands=confirm_commands,
                parallel=parallel,
            )
            for agent_result in result.results:
                if agent_result.success:
                    print(f"\n[bold]{agent_result.agent_name}:[/bold]")
                    print(agent_result.response)
                else:
                    print(f"\n[red]{agent_result.agent_name}: ERROR - {agent_result.error}[/red]")

    app.command(command_name, context_settings={"obj": {"omit_from_assistant": True}})(
        typer.option("--local-model", help="Use local Ollama model", default=None)(
            typer.option("--consensus", help="Aggregate into consensus", default=False)(
                typer.option("--parallel/--no-parallel", default=config.swarm.default_parallel)(
                    _swarm_command
                )
            )
        )
    )


def register_assistant_with_options(
    app: typer.Typer,
    command_name: str = "ask",
    client: Optional[OpenAI] = None,
    client_factory: Optional[Callable[[], OpenAI]] = None,
    add_swarm_command: bool = False,
) -> None:
    """Register assistant commands with local model and parallel options.

    This is a convenience function that registers both the standard ask command
    with --local-model and --parallel options, and optionally a swarm command.

    Args:
        app: The Typer application
        command_name: Name of the ask command
        client: Optional OpenAI client
        client_factory: Optional factory for OpenAI client
        add_swarm_command: Whether to also add the ask-swarm command
    """
    create_enhanced_register_assistant(
        app=app,
        command_name=command_name,
        client=client,
        client_factory=client_factory,
        enable_local_model=True,
        enable_parallel=True,
    )

    if add_swarm_command:
        create_swarm_command(app, command_name="ask-swarm")
