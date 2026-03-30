"""Configuration management for TyperAssistant.

Supports loading configuration from typerassistant.toml files.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional


@dataclass
class ModelConfig:
    """Configuration for a model."""
    provider: str = "openai"
    model: str = "gpt-4-1106-preview"
    host: Optional[str] = None
    temperature: float = 0.7
    api_key: Optional[str] = None


@dataclass
class SwarmConfig:
    """Configuration for agent swarm behavior."""
    max_concurrent: int = 10
    use_async: bool = True
    default_parallel: bool = True


@dataclass
class TyperAssistantConfig:
    """Main configuration class for TyperAssistant."""
    default_model: ModelConfig = field(default_factory=ModelConfig)
    swarm: SwarmConfig = field(default_factory=SwarmConfig)
    ollama_host: Optional[str] = None
    openai_api_key: Optional[str] = None


def _load_toml_file(path: Path) -> dict[str, Any]:
    """Load a TOML file using available libraries."""
    content = path.read_text(encoding="utf-8")

    try:
        import tomllib
        return tomllib.loads(content)
    except ImportError:
        pass

    try:
        import tomli
        return tomli.loads(content)
    except ImportError:
        pass

    raise ImportError(
        "No TOML parser available. Install Python 3.11+ or install 'tomli' package."
    )


def find_config_file(start_path: Optional[Path] = None) -> Optional[Path]:
    """Find typerassistant.toml config file.

    Searches from start_path upwards to the root directory.
    Also checks the current working directory and home directory.
    """
    config_name = "typerassistant.toml"

    if start_path is None:
        start_path = Path.cwd()

    current = start_path.resolve()

    while current != current.parent:
        config_path = current / config_name
        if config_path.exists():
            return config_path
        current = current.parent

    home_config = Path.home() / config_name
    if home_config.exists():
        return home_config

    return None


def load_config(config_path: Optional[Path] = None) -> TyperAssistantConfig:
    """Load configuration from a TOML file.

    If config_path is not provided, searches for typerassistant.toml
    in the current directory hierarchy and home directory.

    Environment variables override config file values:
    - OLLAMA_HOST: overrides ollama_host
    - OPENAI_API_KEY: overrides openai_api_key
    """
    config = TyperAssistantConfig()

    if config_path is None:
        config_path = find_config_file()

    if config_path and config_path.exists():
        try:
            data = _load_toml_file(config_path)

            if "model" in data:
                model_data = data["model"]
                config.default_model = ModelConfig(
                    provider=model_data.get("provider", "openai"),
                    model=model_data.get("model", "gpt-4-1106-preview"),
                    host=model_data.get("host"),
                    temperature=model_data.get("temperature", 0.7),
                    api_key=model_data.get("api_key"),
                )

            if "swarm" in data:
                swarm_data = data["swarm"]
                config.swarm = SwarmConfig(
                    max_concurrent=swarm_data.get("max_concurrent", 10),
                    use_async=swarm_data.get("use_async", True),
                    default_parallel=swarm_data.get("default_parallel", True),
                )

            if "ollama" in data:
                ollama_data = data["ollama"]
                config.ollama_host = ollama_data.get("host")

            if "openai" in data:
                openai_data = data["openai"]
                config.openai_api_key = openai_data.get("api_key")

        except Exception as e:
            raise RuntimeError(f"Failed to load config from {config_path}: {e}")

    if ollama_host := os.environ.get("OLLAMA_HOST"):
        config.ollama_host = ollama_host

    if openai_key := os.environ.get("OPENAI_API_KEY"):
        config.openai_api_key = openai_key

    if config.ollama_host and config.default_model.provider == "ollama":
        config.default_model.host = config.ollama_host

    return config


def get_ollama_host_from_config(config: Optional[TyperAssistantConfig] = None) -> str:
    """Get Ollama host from config or environment."""
    if config and config.ollama_host:
        return config.ollama_host

    if host := os.environ.get("OLLAMA_HOST"):
        return host

    return "http://localhost:11434"
