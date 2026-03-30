import json
import time
from collections.abc import Iterable
from contextlib import redirect_stdout
from dataclasses import KW_ONLY, dataclass, field
from io import StringIO
from textwrap import shorten
from typing import Any, Optional, Type, TypeVar

from rich import print
from rich.panel import Panel
from rich.prompt import Confirm

from ..assistant import Assistant
from ..spec import FunctionCall, FunctionSpec
from .config import Config, load_config

try:
    import ollama
except ImportError:
    ollama = None

OllamaAssistantT = TypeVar("OllamaAssistantT", bound="OllamaAssistant")


@dataclass
class OllamaAssistant(Assistant):
    model: str = "llama2"
    _: KW_ONLY
    host: Optional[str] = None
    config: Optional[Config] = None
    _client: Any = field(default=None, repr=False)
    _conversation_history: list[dict[str, str]] = field(default_factory=list, repr=False)

    def __post_init__(self):
        if self.config is None:
            self.config = load_config()
        if self.host is None:
            self.host = self.config.ollama.host
        if self.model == "llama2" and self.config.ollama.model != "llama2":
            self.model = self.config.ollama.model

    @property
    def client(self) -> Any:
        if self._client is None:
            if ollama is None:
                raise ImportError("ollama package is required for OllamaAssistant. Install with: pip install ollama")
            self._client = ollama.Client(host=self.host)
        return self._client

    @client.setter
    def client(self, value: Any):
        self._client = value

    def ask(
        self,
        query: str,
        thread: Optional[Any] = None,
        use_commands: bool = True,
        confirm_commands: bool = True,
        instructions: Optional[str] = None,
    ) -> str:
        effective_instructions = instructions or self.instructions

        self._conversation_history.append({"role": "user", "content": query})

        messages = [{"role": "system", "content": effective_instructions}]
        messages.extend(self._conversation_history)

        tools = None
        if use_commands:
            tools = self._build_tools()

        max_iterations = 10
        iteration = 0

        while iteration < max_iterations:
            iteration += 1

            response = self.client.chat(
                model=self.model,
                messages=messages,
                tools=tools,
            )

            message = response.get("message", {})

            if message.get("tool_calls"):
                tool_results = self._handle_tool_calls(
                    message["tool_calls"],
                    confirm_commands
                )
                messages.append(message)
                for result in tool_results:
                    messages.append({
                        "role": "tool",
                        "content": result.get("output", ""),
                    })
                continue

            content = message.get("content", "")
            self._conversation_history.append({"role": "assistant", "content": content})
            return content

        raise RuntimeError("Max iterations reached without final response")

    def _build_tools(self) -> list[dict[str, Any]]:
        tools = []
        for func_spec in self.functions():
            tool = {
                "type": "function",
                "function": {
                    "name": func_spec.name,
                    "description": func_spec.description or "None",
                    "parameters": func_spec.json_parameters(),
                },
            }
            tools.append(tool)
        return tools

    def _handle_tool_calls(
        self,
        tool_calls: list[dict[str, Any]],
        confirm_commands: bool
    ) -> list[dict[str, Any]]:
        function_specs = {func.name: func for func in self.functions()}
        function_calls: list[FunctionCall] = []

        for call in tool_calls:
            func_info = call.get("function", {})
            name = func_info.get("name", "")
            args_str = func_info.get("arguments", "{}")

            if isinstance(args_str, str):
                args = json.loads(args_str)
            else:
                args = args_str

            call_id = call.get("id", f"call_{name}")

            if name not in function_specs:
                for func in function_specs.values():
                    if func.name.endswith(name):
                        function = func
                        break
                else:
                    raise ValueError(f"Unknown function {name}")
            else:
                function = function_specs[name]

            function_calls.append(FunctionCall(
                call_id=call_id,
                function=function,
                parameters=args
            ))

        if confirm_commands and function_calls:
            for i, call in enumerate(function_calls, 1):
                argtxt = str(call.parameters).strip("{}")
                command_title = shorten(f"{call.function.name}({argtxt})", 50)
                print(Panel(command_title, border_style="dim", title=f"Command {i}", title_align="left"))
            if not Confirm.ask("Allow the assistant to run these commands?"):
                raise RuntimeError("Aborted by user")

        results = []
        for call in function_calls:
            with redirect_stdout(StringIO()) as buf:
                call.function.action(**call.parameters)
            output = buf.getvalue().rstrip()

            argtxt = str(call.parameters).strip("{}")
            command_title = shorten(f"{call.function.name}({argtxt})", 50)
            print(Panel(output, border_style="dim", title=command_title, title_align="left"))

            results.append({
                "tool_call_id": call.call_id,
                "output": output,
            })

        return results

    def thread(self, thread_id: Optional[str] = None) -> dict[str, Any]:
        return {"id": thread_id or "local_thread", "history": self._conversation_history}

    def add_message(self, content: str, thread: Any) -> dict[str, Any]:
        self._conversation_history.append({"role": "user", "content": content})
        return {"role": "user", "content": content}

    def messages(self, thread: Any) -> list[dict[str, Any]]:
        return list(reversed(self._conversation_history))

    def run_thread(
        self,
        thread: Any,
        use_commands: bool,
        confirm_commands: bool,
        instructions: Optional[str] = None,
    ) -> None:
        pass

    def make_assistant(self, replace: bool) -> dict[str, Any]:
        return {
            "id": f"ollama_{self.name}",
            "name": self.name,
            "instructions": self.instructions,
            "model": self.model,
        }

    def delete_assistant(self) -> None:
        self._conversation_history.clear()

    def clear_history(self) -> None:
        self._conversation_history.clear()
