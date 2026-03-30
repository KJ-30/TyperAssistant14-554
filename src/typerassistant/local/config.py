import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Any

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib


@dataclass
class OllamaConfig:
    host: str = "http://localhost:11434"
    model: str = "llama2"
    timeout: int = 120

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "OllamaConfig":
        return cls(
            host=data.get("host", "http://localhost:11434"),
            model=data.get("model", "llama2"),
            timeout=data.get("timeout", 120),
        )


@dataclass
class MultiAgentConfig:
    max_concurrent: int = 5
    timeout: int = 300

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MultiAgentConfig":
        return cls(
            max_concurrent=data.get("max_concurrent", 5),
            timeout=data.get("timeout", 300),
        )


@dataclass
class Config:
    ollama: OllamaConfig = field(default_factory=OllamaConfig)
    multi_agent: MultiAgentConfig = field(default_factory=MultiAgentConfig)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Config":
        ollama_data = data.get("ollama", {})
        multi_agent_data = data.get("multi_agent", {})
        return cls(
            ollama=OllamaConfig.from_dict(ollama_data),
            multi_agent=MultiAgentConfig.from_dict(multi_agent_data),
        )


def find_config_file() -> Optional[Path]:
    cwd = Path.cwd()
    for path in [cwd] + list(cwd.parents):
        config_path = path / "typerassistant.toml"
        if config_path.exists():
            return config_path
    home_config = Path.home() / "typerassistant.toml"
    if home_config.exists():
        return home_config
    return None


def load_config(config_path: Optional[Path] = None) -> Config:
    if config_path is None:
        config_path = find_config_file()

    if config_path is None or not config_path.exists():
        config = Config()
        if "OLLAMA_HOST" in os.environ:
            config.ollama.host = os.environ["OLLAMA_HOST"]
        return config

    with open(config_path, "rb") as f:
        data = tomllib.load(f)

    config = Config.from_dict(data)

    if "OLLAMA_HOST" in os.environ:
        config.ollama.host = os.environ["OLLAMA_HOST"]

    return config


def get_ollama_host() -> str:
    config = load_config()
    return config.ollama.host
