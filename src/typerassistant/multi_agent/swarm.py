import asyncio
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, List, Optional, Union
from concurrent.futures import ThreadPoolExecutor


@dataclass
class AgentSwarm:
    """Orchestrates multiple agents for parallel execution."""

    agents: List[Any] = field(default_factory=list)
    max_workers: int = 4
    _executor: ThreadPoolExecutor = field(init=False)

    def __post_init__(self):
        self._executor = ThreadPoolExecutor(max_workers=self.max_workers)

    def add_agent(self, agent: Any) -> None:
        """Add an agent to the swarm."""
        self.agents.append(agent)

    def remove_agent(self, agent: Any) -> None:
        """Remove an agent from the swarm."""
        if agent in self.agents:
            self.agents.remove(agent)

    def run_parallel(
        self,
        task: Callable[[Any], Any],
        *args: Any,
        **kwargs: Any,
    ) -> List[Any]:
        """Run a task on all agents in parallel using threads."""
        futures = [
            self._executor.submit(task, agent, *args, **kwargs)
            for agent in self.agents
        ]
        return [future.result() for future in futures]

    def run_sequential(
        self,
        task: Callable[[Any], Any],
        *args: Any,
        **kwargs: Any,
    ) -> List[Any]:
        """Run a task on all agents sequentially."""
        results = []
        for agent in self.agents:
            results.append(task(agent, *args, **kwargs))
        return results

    async def run_async(
        self,
        task: Callable[[Any], Awaitable[Any]],
        *args: Any,
        **kwargs: Any,
    ) -> List[Any]:
        """Run an async task on all agents in parallel."""
        tasks = [
            asyncio.create_task(task(agent, *args, **kwargs))
            for agent in self.agents
        ]
        return await asyncio.gather(*tasks)

    def ask_all(
        self,
        query: str,
        parallel: bool = True,
        **kwargs: Any,
    ) -> Dict[str, str]:
        """Ask a question to all agents and return their responses."""
        def ask_agent(agent):
            response = agent.ask(query, **kwargs)
            return (getattr(agent, 'name', str(agent)), response)

        if parallel:
            results = self.run_parallel(ask_agent)
        else:
            results = self.run_sequential(ask_agent)

        return dict(results)

    def aggregate_responses(
        self,
        responses: Dict[str, str],
        aggregator: Optional[Callable[[List[str]], str]] = None,
    ) -> str:
        """Aggregate responses from multiple agents."""
        if aggregator is not None:
            return aggregator(list(responses.values()))

        # Default aggregation: combine all responses with agent names
        result = []
        for name, response in responses.items():
            result.append(f"[{name}]:\n{response}\n")
        return "\n".join(result)

    def broadcast(
        self,
        message: str,
        parallel: bool = True,
    ) -> Dict[str, Any]:
        """Broadcast a message to all agents."""
        def send_message(agent):
            if hasattr(agent, 'add_message'):
                thread = getattr(agent, 'thread', lambda: None)()
                if thread:
                    agent.add_message(message, thread)
            return (getattr(agent, 'name', str(agent)), True)

        if parallel:
            results = self.run_parallel(send_message)
        else:
            results = self.run_sequential(send_message)

        return dict(results)

    def close(self) -> None:
        """Clean up resources."""
        self._executor.shutdown(wait=True)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
