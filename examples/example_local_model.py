#!/usr/bin/env python3
"""Example demonstrating the use of local Ollama model with TyperAssistant."""

import typer
from typerassistant import register_assistant, OllamaAssistant, AgentSwarm

app = typer.Typer()


@app.command()
def hello(name: str = typer.Argument("World", help="The name to greet")):
    """Say hello to someone."""
    typer.echo(f"Hello {name}!")


@app.command()
def add(a: int = typer.Argument(..., help="First number"), b: int = typer.Argument(..., help="Second number")):
    """Add two numbers."""
    typer.echo(f"{a} + {b} = {a + b}")


@app.command()
def multiply(a: int = typer.Argument(..., help="First number"), b: int = typer.Argument(..., help="Second number")):
    """Multiply two numbers."""
    typer.echo(f"{a} * {b} = {a * b}")


# Register the assistant with enhanced options
register_assistant(app)


@app.command()
def test_local_model(query: str = "What commands are available?"):
    """Test the local Ollama model directly."""
    from typerassistant import Config

    config = Config.load()
    typer.echo(f"Using Ollama host: {config.ollama_host}")
    typer.echo(f"Default model: {config.default_model}")

    # Create a local assistant
    assistant = OllamaAssistant(
        name="TestAssistant",
        instructions="You are a helpful assistant that can answer questions.",
        model=config.default_model,
        ollama_host=config.ollama_host,
    )

    # Ask a question
    response = assistant.ask(query)
    typer.echo(f"\nResponse:\n{response}")


@app.command()
def test_multi_agent(query: str = "What is the meaning of life?"):
    """Test multi-agent parallel execution."""
    from typerassistant import Config

    config = Config.load()

    # Create multiple agents
    agents = [
        OllamaAssistant(
            name=f"Agent_{i}",
            instructions=f"You are agent {i}. Provide a unique perspective.",
            model=config.default_model,
            ollama_host=config.ollama_host,
        )
        for i in range(3)
    ]

    # Use AgentSwarm to run them in parallel
    with AgentSwarm(agents, max_workers=3) as swarm:
        typer.echo("Asking multiple agents in parallel...")
        responses = swarm.ask_all(query, parallel=True)

        typer.echo("\n=== Responses from all agents ===")
        for name, response in responses.items():
            typer.echo(f"\n--- {name} ---\n{response}")

        # Aggregate responses
        aggregated = swarm.aggregate_responses(responses)
        typer.echo("\n=== Aggregated Response ===")
        typer.echo(aggregated)


if __name__ == "__main__":
    app()
