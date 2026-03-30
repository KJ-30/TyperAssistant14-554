#!/usr/bin/env python3
"""Test script to verify the new functionality."""

import sys
sys.path.insert(0, 'src')

# Test 1: Import all new classes
print("Test 1: Importing new classes...")
from typerassistant import (
    Assistant,
    TyperAssistant,
    register_assistant,
    OllamaAssistant,
    AgentSwarm,
    Config,
    EnhancedTyperAssistant
)
print("  ✓ All classes imported successfully")

# Test 2: Check Config class
print("\nTest 2: Testing Config class...")
config = Config.load()
print(f"  ✓ Ollama host: {config.ollama_host}")
print(f"  ✓ Default model: {config.default_model}")
print(f"  ✓ Max workers: {config.max_workers}")

# Test 3: Check OllamaAssistant inheritance
print("\nTest 3: Checking OllamaAssistant inheritance...")
assert issubclass(OllamaAssistant, Assistant), "OllamaAssistant must inherit from Assistant"
print("  ✓ OllamaAssistant correctly inherits from Assistant")

# Test 4: Check AgentSwarm functionality
print("\nTest 4: Testing AgentSwarm...")
swarm = AgentSwarm(max_workers=4)
assert swarm.max_workers == 4, "AgentSwarm max_workers should be 4"
print("  ✓ AgentSwarm created successfully")

# Test 5: Verify backward compatibility with register_assistant
print("\nTest 5: Testing register_assistant backward compatibility...")
import typer
app = typer.Typer()
register_assistant(app)  # This should work exactly as before
print("  ✓ register_assistant called successfully (backward compatible)")

print("\n=== All tests passed! ===")
