"""Example: Using TyperAssistant with multiple agents in parallel.

This example demonstrates how to use the AgentSwarm for parallel agent execution.

Prerequisites:
    pip install typerassistant[all]

Usage:
    python example_multi_agent.py consensus "What is Python?"
    python example_multi_agent.py parallel-tasks "Write a haiku about coding"
"""
import getpass

import typer

from typerassistant import OllamaAssistant
from typerassistant.multi_agent import AgentSwarm

app = typer.Typer(name="typerassistant_multi_agent_example")


@app.command()
def consensus(query: str, local_model: str = "llama2"):
    """Get consensus from multiple agents on a query.

    Args:
        query: The question or task for the agents
        local_model: The Ollama model to use (default: llama2)
    """
    # Create multiple agents with different configurations
    agents = [
        OllamaAssistant(
            name=f"agent-{i}",
            model=local_model,
            instructions=f"You are Agent {i}, a helpful AI assistant. Provide concise answers."
        )
        for i in range(3)
    ]

    swarm = AgentSwarm(agents=agents)
    result = swarm.consensus(query=query, parallel=True)

    print("\n[bold green]Consensus Result:[/bold green]")
    print(result)


@app.command()
def parallel_tasks(query: str, local_model: str = "llama2"):
    """Execute the same query across multiple agents in parallel.

    Args:
        query: The question or task for the agents
        local_model: The Ollama model to use (default: llama2)
    """
    agents = [
        OllamaAssistant(
            name=f"agent-{i}",
            model=local_model,
            temperature=0.5 + (i * 0.1),  # Different temperatures for variety
        )
        for i in range(3)
    ]

    swarm = AgentSwarm(agents=agents, max_concurrent=3)
    results = swarm.ask(query=query, parallel=True)

    print("\n[bold]Individual Agent Responses:[/bold]")
    for result in results.results:
        if result.success:
            print(f"\n[bold]{result.agent_name}:[/bold]")
            print(result.response)
        else:
            print(f"\n[red]{result.agent_name}: ERROR - {result.error}[/red]")


@app.command()
def best_of(query: str, local_model: str = "llama2"):
    """Get the best response from multiple agents.

    Args:
        query: The question or task for the agents
        local_model: The Ollama model to use (default: llama2)
    """
    agents = [
        OllamaAssistant(
            name=f"creative-agent-{i}",
            model=local_model,
            instructions="You are a creative assistant. Give unique and interesting answers."
        )
        for i in range(3)
    ]

    evaluator = OllamaAssistant(
        name="evaluator",
        model=local_model,
        instructions="You are an evaluator. Select the best response based on clarity and usefulness."
    )

    swarm = AgentSwarm(agents=agents)
    best_result = swarm.best_of(query=query, evaluator=evaluator, parallel=True)

    print(f"\n[bold green]Best Response (from {best_result.agent_name}):[/bold green]")
    print(best_result.response)


@app.command()
def say_hello(name: str):
    """Say hello to someone."""
    print(f"Hello, {name}!")


if __name__ == "__main__":
    app()
