import json
import os
import time
from collections.abc import Iterable
from contextlib import redirect_stdout
from dataclasses import KW_ONLY, dataclass, field
from io import StringIO
from textwrap import shorten
from typing import Optional, Type, TypeVar
from urllib.parse import urljoin

import requests
from rich import print
from rich.panel import Panel
from rich.prompt import Confirm

from ..assistant import Assistant, MAX_RUN_ITERATIONS, RUN_ITERATION_SLEEP
from ..spec import FunctionCall, FunctionSpec

OllamaAssistantT = TypeVar("OllamaAssistantT", bound="OllamaAssistant")


@dataclass
class OllamaAssistant(Assistant):
    """An assistant that uses a local Ollama model instead of OpenAI API."""

    _: KW_ONLY
    model: str = "llama3"
    ollama_host: Optional[str] = None
    api_base: str = field(init=False)
    _session: requests.Session = field(init=False, default_factory=requests.Session)
    # Override the client field to provide a mock client instead of OpenAI
    client: None = None

    def __post_init__(self):
        if self.ollama_host is None:
            self.ollama_host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
        self.api_base = urljoin(self.ollama_host, "/api/")

    @classmethod
    def from_id(cls: Type[OllamaAssistantT], assistant_id: str, client=None) -> OllamaAssistantT:
        """Retrieve an assistant by ID (not applicable for local models, creates a new instance)."""
        return cls(name=assistant_id)

    def make_assistant(self, replace: bool = False):
        """Local models don't need remote registration, return a mock object."""
        return type("LocalAssistant", (), {"id": f"local_{self.name}", "name": self.name})()

    def delete_assistant(self):
        """Local models don't need remote deletion."""
        pass

    def thread(self, thread_id: Optional[str] = None):
        """Create or retrieve a thread (simulated for local models)."""
        return type("LocalThread", (), {"id": thread_id or f"thread_{int(time.time())}"})()

    def add_message(self, content: str, thread):
        """Add a message to the thread (simulated)."""
        return type("LocalMessage", (), {"content": content})()

    def messages(self, thread):
        """Get messages from the thread (simulated, returns empty list for now)."""
        return []

    def run_thread(
        self, thread, use_commands: bool, confirm_commands: bool, instructions: Optional[str] = None
    ):
        """Run the thread with the local model."""
        pass

    def ask(
        self,
        query: str,
        thread=None,
        use_commands: bool = True,
        confirm_commands: bool = True,
        instructions: Optional[str] = None,
    ) -> str:
        """Ask the local Ollama model a question."""
        if thread is None:
            thread = self.thread()

        messages = [{"role": "user", "content": query}]

        if instructions:
            messages.insert(0, {"role": "system", "content": instructions})
        else:
            messages.insert(0, {"role": "system", "content": self.instructions})

        tools = []
        if use_commands:
            tools = [{"type": "function", "function": func.schema()} for func in self.functions()]

        iterations = 0
        while iterations < MAX_RUN_ITERATIONS:
            iterations += 1

            payload = {
                "model": self.model,
                "messages": messages,
                "tools": tools if tools else None,
                "stream": False,
            }

            response = self._session.post(
                urljoin(self.api_base, "chat"),
                json=payload,
                headers={"Content-Type": "application/json"},
            )
            response.raise_for_status()
            result = response.json()

            message = result.get("message", {})
            messages.append(message)

            tool_calls = message.get("tool_calls", [])
            if tool_calls and use_commands:
                iterations = 0
                formatted_calls = [
                    type("ToolCall", (), {
                        "id": call.get("id", f"call_{i}"),
                        "type": "function",
                        "function": type("FunctionCall", (), {
                            "name": call["function"]["name"],
                            "arguments": json.dumps(call["function"]["arguments"])
                        })()
                    })()
                    for i, call in enumerate(tool_calls)
                ]

                results = self.tool_calls(formatted_calls, confirm_commands)

                for result in results:
                    messages.append({
                        "role": "tool",
                        "tool_call_id": result["tool_call_id"],
                        "content": result["output"],
                    })
                continue

            return message.get("content", "")

        raise RuntimeError("Max iterations reached without completion")

    def tool_calls(self, calls, confirm_commands: bool):
        """Handle tool calls from the local model."""
        function_specs = {func.name: func for func in self.functions()}

        function_calls: list[FunctionCall] = []
        for call in calls:
            if call.type == "function":
                name = call.function.name
                args = json.loads(call.function.arguments)
            else:
                raise ValueError(f"Unexpected call type {call.type}")

            if name not in function_specs:
                for func in function_specs.values():
                    if func.name.endswith(name):
                        function = func
                        break
                else:
                    raise ValueError(f"Unknown function {name}")
            else:
                function = function_specs[name]

            function_calls.append(FunctionCall(call_id=call.id, function=function, parameters=args))

        if confirm_commands:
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
            result = {"tool_call_id": call.call_id, "output": output}
            results.append(result)

            argtxt = str(call.parameters).strip("{}")
            command_title = shorten(f"{call.function.name}({argtxt})", 50)
            print(Panel(output, border_style="dim", title=command_title, title_align="left"))

        return results
