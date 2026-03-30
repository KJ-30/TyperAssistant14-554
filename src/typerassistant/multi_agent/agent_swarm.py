from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Union

from rich import print
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn
from rich.table import Table

try:
    import aiohttp
except ImportError:
    aiohttp = None

from ..assistant import Assistant
from ..local.config import Config, load_config


@dataclass
class AgentTask:
    query: str
    agent_name: Optional[str] = None
    agent_index: Optional[int] = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentResult:
    task: AgentTask
    agent_name: str
    response: str
    success: bool = True
    error: Optional[str] = None
    duration: float = 0.0

    def dict(self) -> dict[str, Any]:
        return {
            "agent_name": self.agent_name,
            "response": self.response,
            "success": self.success,
            "error": self.error,
            "duration": self.duration,
        }


@dataclass
class AgentSwarm:
    agents: list[Assistant]
    _: KW_ONLY
    max_concurrent: int = 5
    timeout: int = 300
    config: Optional[Config] = None
    _results: list[AgentResult] = field(default_factory=list, repr=False)

    def __post_init__(self):
        if self.config is None:
            self.config = load_config()
        if self.max_concurrent == 5 and self.config.multi_agent.max_concurrent != 5:
            self.max_concurrent = self.config.multi_agent.max_concurrent
        if self.timeout == 300 and self.config.multi_agent.timeout != 300:
            self.timeout = self.config.multi_agent.timeout

    def execute(
        self,
        tasks: list[AgentTask],
        progress_callback: Optional[Callable[[AgentResult], None]] = None,
    ) -> list[AgentResult]:
        return asyncio.run(self._execute_async(tasks, progress_callback))

    async def _execute_async(
        self,
        tasks: list[AgentTask],
        progress_callback: Optional[Callable[[AgentResult], None]] = None,
    ) -> list[AgentResult]:
        semaphore = asyncio.Semaphore(self.max_concurrent)
        results: list[AgentResult] = []

        async def run_task(task: AgentTask) -> AgentResult:
            async with semaphore:
                return await self._run_single_task(task)

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            console=Console(),
        ) as progress:
            main_task = progress.add_task("[cyan]Executing tasks...", total=len(tasks))

            futures = [run_task(task) for task in tasks]

            for future in asyncio.as_completed(futures):
                result = await future
                results.append(result)
                if progress_callback:
                    progress_callback(result)
                progress.update(main_task, advance=1)

        self._results = results
        return results

    async def _run_single_task(self, task: AgentTask) -> AgentResult:
        start_time = time.time()

        agent: Optional[Assistant] = None
        if task.agent_index is not None and 0 <= task.agent_index < len(self.agents):
            agent = self.agents[task.agent_index]
        elif task.agent_name is not None:
            for a in self.agents:
                if a.name == task.agent_name:
                    agent = a
                    break

        if agent is None:
            agent = self.agents[0] if self.agents else None

        if agent is None:
            return AgentResult(
                task=task,
                agent_name="none",
                response="",
                success=False,
                error="No agent available",
                duration=time.time() - start_time,
            )

        try:
            loop = asyncio.get_event_loop()
            response = await asyncio.wait_for(
                loop.run_in_executor(None, agent.ask, task.query),
                timeout=self.timeout,
            )
            return AgentResult(
                task=task,
                agent_name=agent.name,
                response=response,
                success=True,
                duration=time.time() - start_time,
            )
        except asyncio.TimeoutError:
            return AgentResult(
                task=task,
                agent_name=agent.name,
                response="",
                success=False,
                error=f"Task timed out after {self.timeout} seconds",
                duration=time.time() - start_time,
            )
        except Exception as e:
            return AgentResult(
                task=task,
                agent_name=agent.name,
                response="",
                success=False,
                error=str(e),
                duration=time.time() - start_time,
            )

    def execute_parallel(
        self,
        queries: list[str],
        agent_names: Optional[list[str]] = None,
    ) -> list[AgentResult]:
        tasks = []
        for i, query in enumerate(queries):
            task = AgentTask(
                query=query,
                agent_name=agent_names[i] if agent_names and i < len(agent_names) else None,
            )
            tasks.append(task)
        return self.execute(tasks)

    def broadcast(
        self,
        query: str,
        agent_names: Optional[list[str]] = None,
    ) -> list[AgentResult]:
        tasks = []
        for i, agent in enumerate(self.agents):
            if agent_names and agent.name not in agent_names:
                continue
            task = AgentTask(query=query, agent_name=agent.name, agent_index=i)
            tasks.append(task)
        return self.execute(tasks)

    def get_results(self) -> list[AgentResult]:
        return self._results

    def summarize_results(self) -> dict[str, Any]:
        if not self._results:
            return {"total": 0, "successful": 0, "failed": 0}

        successful = sum(1 for r in self._results if r.success)
        failed = len(self._results) - successful
        total_duration = sum(r.duration for r in self._results)

        return {
            "total": len(self._results),
            "successful": successful,
            "failed": failed,
            "total_duration": total_duration,
            "avg_duration": total_duration / len(self._results),
        }

    def display_results(self) -> None:
        table = Table(title="Agent Swarm Results")
        table.add_column("Agent", style="cyan")
        table.add_column("Status", style="green")
        table.add_column("Duration", style="yellow")
        table.add_column("Response Preview", style="white")

        for result in self._results:
            status = "[green]Success[/green]" if result.success else f"[red]Failed: {result.error}[/red]"
            preview = result.response[:100] + "..." if len(result.response) > 100 else result.response
            table.add_row(
                result.agent_name,
                status,
                f"{result.duration:.2f}s",
                preview,
            )

        Console().print(table)

        summary = self.summarize_results()
        print(Panel(
            f"Total: {summary['total']} | "
            f"Successful: {summary['successful']} | "
            f"Failed: {summary['failed']} | "
            f"Avg Duration: {summary['avg_duration']:.2f}s",
            title="Summary",
            border_style="blue",
        ))

    def add_agent(self, agent: Assistant) -> None:
        self.agents.append(agent)

    def remove_agent(self, agent_name: str) -> bool:
        for i, agent in enumerate(self.agents):
            if agent.name == agent_name:
                self.agents.pop(i)
                return True
        return False
