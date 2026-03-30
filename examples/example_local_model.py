"""Example: Using TyperAssistant with local Ollama models.

This example demonstrates how to use TyperAssistant with local Ollama models
instead of OpenAI API.

Prerequisites:
    1. Install Ollama: https://ollama.ai/
    2. Pull a model: ollama pull llama2
    3. Install typerassistant with local support:
       pip install typerassistant[local]

Usage:
    python example_local_model.py ask "Please greet me by name"
    python example_local_model.py ask --local-model mistral "What can you do?"
"""
import getpass

import typer

from typerassistant import register_assistant
from typerassistant.cli import register_assistant_with_options

app = typer.Typer(name="typerassistant_local_example")

# Use the enhanced register_assistant with --local-model and --parallel options
register_assistant_with_options(app, add_swarm_command=True)


@app.command()
def say_hello(name: str):
    """Say hello to someone."""
    print(f"Hello, {name}!")


@app.command()
def get_current_user():
    """Get the current system user."""
    print(getpass.getuser())


@app.command()
def calculate(expression: str):
    """Evaluate a simple mathematical expression."""
    try:
        result = eval(expression)
        print(f"Result: {result}")
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    app()
