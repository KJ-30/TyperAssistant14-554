import json
import os
from collections.abc import Iterable
from contextlib import redirect_stdout
from dataclasses import KW_ONLY, dataclass, field
from io import StringIO
from textwrap import shorten
from typing import Optional, Type, TypeVar

from rich import print
from rich.panel import Panel
from rich.prompt import Confirm

from ..assistant import Assistant
from ..spec import FunctionSpec

AssistantT = TypeVar("AssistantT", bound="OllamaAssistant")

DEFAULT_OLLAMA_HOST = "http://localhost:11434"


def get_ollama_host() -> str:
    """Get Ollama host URL from environment variable or default."""
    return os.environ.get("OLLAMA_HOST", DEFAULT_OLLAMA_HOST)


try:
    import ollama
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False


@dataclass
class OllamaAssistant(Assistant):
    """An assistant that uses a local Ollama model for inference.

    This class extends the base Assistant to provide local model support
    through Ollama, eliminating the need for OpenAI API calls.
    """

    name: str
    _: KW_ONLY
    model: str = "llama2"
    instructions: str = "The agent is a helpful assistant. Its behavior and capabilities can be extended via the 'typerassistant' python package's API."
    host: str = field(default_factory=get_ollama_host)
    temperature: float = 0.7
    _client: Optional[object] = field(default=None, init=False)
    _conversation_history: list[dict] = field(default_factory=list, init=False)

    def __post_init__(self):
        """Initialize the Ollama client."""
        if not OLLAMA_AVAILABLE:
            raise ImportError(
                "The 'ollama' package is required for OllamaAssistant. "
                "Install it with: pip install ollama"
            )
        self._client = ollama.Client(host=self.host)

    @classmethod
    def from_id(cls: Type[AssistantT], assistant_id: str, host: Optional[str] = None) -> AssistantT:
        """Create an OllamaAssistant from a model name (used as assistant_id).

        For OllamaAssistant, the assistant_id is interpreted as the model name.
        """
        host = host or get_ollama_host()
        return cls(
            name=assistant_id,
            model=assistant_id,
            host=host,
        )

    def functions(self) -> Iterable[FunctionSpec]:
        """Returns an iterable of FunctionSpecs describing the function calling tools of this assistant."""
        yield from []

    def ask(
        self,
        query: str,
        thread: Optional[object] = None,
        use_commands: bool = True,
        confirm_commands: bool = True,
        instructions: Optional[str] = None,
    ) -> str:
        """Ask the assistant a question, returning the response.

        This method communicates with the local Ollama model and handles
        function calling if enabled.
        """
        system_prompt = instructions or self.instructions

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": query},
        ]

        available_functions = list(self.functions())

        if use_commands and available_functions:
            tools_desc = self._format_tools_description(available_functions)
            messages[0]["content"] += f"\n\nYou have access to the following tools:\n{tools_desc}\n\nWhen you need to use a tool, respond with a JSON object in this format: {{\"tool\": \"tool_name\", \"parameters\": {{...}}}}"

        max_iterations = 10
        iteration = 0

        while iteration < max_iterations:
            iteration += 1

            try:
                response = self._client.chat(
                    model=self.model,
                    messages=messages,
                    options={"temperature": self.temperature},
                )
            except Exception as e:
                raise RuntimeError(f"Ollama API error: {e}")

            assistant_message = response["message"]["content"]

            if use_commands and available_functions:
                try:
                    tool_call = json.loads(assistant_message)
                    if isinstance(tool_call, dict) and "tool" in tool_call:
                        tool_name = tool_call["tool"]
                        tool_params = tool_call.get("parameters", {})

                        func_spec = next(
                            (f for f in available_functions if f.name == tool_name),
                            None
                        )

                        if func_spec:
                            if confirm_commands:
                                argtxt = str(tool_params).strip("{}")
                                command_title = shorten(f"{tool_name}({argtxt})", 50)
                                print(Panel(command_title, border_style="dim", title="Command", title_align="left"))
                                if not Confirm.ask("Allow the assistant to run this command?"):
                                    raise RuntimeError("Aborted by user")

                            with redirect_stdout(StringIO()) as buf:
                                result = func_spec.action(**tool_params)
                            output = buf.getvalue().rstrip()

                            print(Panel(output, border_style="dim", title=command_title, title_align="left"))

                            messages.append({"role": "assistant", "content": assistant_message})
                            messages.append({
                                "role": "user",
                                "content": f"Tool result: {output or result}"
                            })
                            continue
                except json.JSONDecodeError:
                    pass

            return assistant_message

        return "Maximum iterations reached without a final answer."

    def _format_tools_description(self, functions: list[FunctionSpec]) -> str:
        """Format function specifications for inclusion in the system prompt."""
        descriptions = []
        for func in functions:
            params_desc = ", ".join(
                f"{p.name}: {p.description}" for p in func.parameters
            )
            descriptions.append(f"- {func.name}({params_desc}): {func.description}")
        return "\n".join(descriptions)

    def thread(self, thread_id: Optional[str] = None) -> object:
        """OllamaAssistant doesn't use threads, returns a placeholder."""
        return {"id": thread_id or "local"}

    def add_message(self, content: str, thread: object) -> object:
        """OllamaAssistant doesn't use thread messages, returns a placeholder."""
        return {"role": "user", "content": content}

    def messages(self, thread: object) -> list:
        """OllamaAssistant doesn't use thread messages, returns empty list."""
        return []

    def run_thread(
        self, thread: object, use_commands: bool, confirm_commands: bool, instructions: Optional[str] = None
    ):
        """OllamaAssistant doesn't use run threads, this is a no-op."""
        pass

    def tool_calls(self, calls: list, confirm_commands: bool) -> list:
        """OllamaAssistant handles tool calls within ask(), this is not used."""
        return []

    def make_assistant(self, replace: bool) -> object:
        """OllamaAssistant doesn't create remote assistants, returns a placeholder."""
        return {"id": "local", "name": self.name}

    def delete_assistant(self):
        """OllamaAssistant doesn't delete remote assistants, this is a no-op."""
        pass
