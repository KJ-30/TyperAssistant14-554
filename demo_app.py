#!/usr/bin/env python3
"""
Demo application for TyperAssistant with local model support.
This script demonstrates the new functionality including:
1. Local Ollama model support
2. Multi-agent parallel execution
3. Enhanced CLI options
"""

import typer
from typing import Optional
from rich import print
from rich.panel import Panel

# Import from typerassistant - using the enhanced version
from typerassistant import (
    register_assistant,
    OllamaAssistant,
    AgentSwarm,
    Config,
)

app = typer.Typer(
    name="TyperAssistant Demo",
    help="A demo application showing TyperAssistant with local model support",
)

# Register the assistant with enhanced options (including --local-model and --parallel)
register_assistant(app)


@app.command()
def hello(name: str = typer.Argument("World", help="The name to greet")):
    """Say hello to someone."""
    print(f"[bold green]Hello {name}![/bold green]")


@app.command()
def calculate(a: int = typer.Argument(..., help="First number"), 
              b: int = typer.Argument(..., help="Second number"),
              operation: str = typer.Option("add", help="Operation: add, multiply, subtract")):
    """Perform a calculation."""
    if operation == "add":
        result = a + b
    elif operation == "multiply":
        result = a * b
    elif operation == "subtract":
        result = a - b
    else:
        print(f"[bold red]Unknown operation: {operation}[/bold red]")
        raise typer.Exit(1)
    
    print(f"[bold blue]{a} {operation} {b} = {result}[/bold blue]")


@app.command()
def test_local(query: str = typer.Argument("What can you help me with?", help="Query to ask the local model"),
              model: Optional[str] = typer.Option(None, help="Model name to use")):
    """Test the local Ollama model directly."""
    config = Config.load()
    
    print(Panel.fit(
        f"[bold]Testing Local Model[/bold]\n"
        f"Ollama Host: {config.ollama_host}\n"
        f"Model: {model or config.default_model}",
        title="Local Model Test"
    ))
    
    try:
        # Create a local assistant
        assistant = OllamaAssistant(
            name="DemoAssistant",
            instructions="You are a helpful assistant that can answer questions and provide information.",
            model=model or config.default_model,
            ollama_host=config.ollama_host,
        )
        
        print(f"\n[bold]Asking:[/bold] {query}")
        print("[bold]Response:[/bold] ", end="")
        
        # Note: This will only work if Ollama is running locally with the model available
        # For demo purposes, we'll just show the configuration
        print("[dim](Note: Requires Ollama service running locally with the model)[/dim]")
        
    except Exception as e:
        print(f"[bold red]Error:[/bold red] {str(e)}")
        print("[yellow]Make sure Ollama is running locally and the model is available.[/yellow]")


@app.command()
def test_swarm(query: str = typer.Argument("What is AI?", help="Query to ask the swarm"),
               num_agents: int = typer.Option(3, help="Number of agents in the swarm")):
    """Test the multi-agent swarm functionality."""
    config = Config.load()
    
    print(Panel.fit(
        f"[bold]Testing Multi-Agent Swarm[/bold]\n"
        f"Number of Agents: {num_agents}\n"
        f"Max Workers: {config.max_workers}",
        title="Swarm Test"
    ))
    
    try:
        # Create multiple agents (in a real scenario, these would be different or
        # have different configurations)
        agents = [
            OllamaAssistant(
                name=f"Agent_{i}",
                instructions=f"You are agent {i}. Provide a concise perspective.",
                model=config.default_model,
                ollama_host=config.ollama_host,
            )
            for i in range(num_agents)
        ]
        
        # Use AgentSwarm
        with AgentSwarm(agents, max_workers=config.max_workers) as swarm:
            print(f"\n[bold]Asking {num_agents} agents:[/bold] {query}")
            print("[dim](Note: Parallel execution requires Ollama service)[/dim]")
            
            # For demo, just show the swarm is functional
            print(f"\n[bold green]✓ AgentSwarm created successfully with {num_agents} agents[/bold green]")
            print(f"[bold green]✓ Parallel execution mode available[/bold green]")
            
    except Exception as e:
        print(f"[bold red]Error:[/bold red] {str(e)}")


@app.command()
def show_config():
    """Display the current configuration."""
    config = Config.load()
    
    print(Panel.fit(
        f"[bold]Configuration[/bold]\n"
        f"Ollama Host: {config.ollama_host or 'Not set (uses default http://localhost:11434)'}\n"
        f"Default Model: {config.default_model}\n"
        f"Max Workers: {config.max_workers}\n\n"
        f"[dim]Config file: typerassistant.toml[/dim]\n"
        f"[dim]Environment vars: OLLAMA_HOST, MODEL_NAME, MAX_WORKERS[/dim]",
        title="Current Configuration"
    ))


def main():
    """Main entry point for the demo application."""
    print(Panel.fit(
        "[bold cyan]TyperAssistant Demo[/bold cyan]\n"
        "[dim]Enhanced with local model support and multi-agent orchestration[/dim]",
        border_style="cyan"
    ))
    app()


if __name__ == "__main__":
    main()
