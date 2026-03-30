import os
from dataclasses import dataclass, field
from typing import Optional, Dict, Any

try:
    import tomllib as toml
except ImportError:
    import tomli as toml


@dataclass
class Config:
    """Configuration for TyperAssistant."""

    ollama_host: Optional[str] = None
    default_model: str = "llama3"
    max_workers: int = 4
    settings: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_file(cls, path: str = "typerassistant.toml") -> "Config":
        """Load configuration from a TOML file."""
        if not os.path.exists(path):
            return cls()

        with open(path, "rb") as f:
            data = toml.load(f)

        config = cls()

        if "ollama" in data:
            ollama_config = data["ollama"]
            config.ollama_host = ollama_config.get("host")
            config.default_model = ollama_config.get("model", config.default_model)

        if "multi_agent" in data:
            agent_config = data["multi_agent"]
            config.max_workers = agent_config.get("max_workers", config.max_workers)

        config.settings = data
        return config

    @classmethod
    def from_env(cls) -> "Config":
        """Load configuration from environment variables."""
        config = cls()

        ollama_host = os.getenv("OLLAMA_HOST")
        if ollama_host:
            config.ollama_host = ollama_host

        default_model = os.getenv("DEFAULT_MODEL")
        if default_model:
            config.default_model = default_model

        max_workers = os.getenv("MAX_WORKERS")
        if max_workers:
            try:
                config.max_workers = int(max_workers)
            except ValueError:
                pass

        return config

    @classmethod
    def load(cls, path: str = "typerassistant.toml") -> "Config":
        """Load configuration from file and environment, with environment taking precedence."""
        file_config = cls.from_file(path)
        env_config = cls.from_env()

        # Merge with environment taking precedence
        merged_config = cls()

        if env_config.ollama_host is not None:
            merged_config.ollama_host = env_config.ollama_host
        else:
            merged_config.ollama_host = file_config.ollama_host

        merged_config.default_model = env_config.default_model or file_config.default_model
        merged_config.max_workers = env_config.max_workers or file_config.max_workers

        merged_config.settings = {**file_config.settings, **env_config.settings}

        return merged_config
