import asyncio
import importlib.util
from dataclasses import dataclass, field
from typing import Optional

from rich import print
from rich.panel import Panel

from ..assistant import Assistant

AIOHTTP_AVAILABLE = importlib.util.find_spec("aiohttp") is not None


@dataclass
class AgentResult:
    """Result from a single agent in the swarm."""
    agent_name: str
    query: str
    response: str
    success: bool = True
    error: Optional[str] = None


@dataclass
class SwarmResult:
    """Aggregated result from the entire swarm."""
    query: str
    results: list[AgentResult] = field(default_factory=list)

    def get_successful_responses(self) -> list[str]:
        """Get all successful responses."""
        return [r.response for r in self.results if r.success]

    def get_failed_agents(self) -> list[str]:
        """Get names of agents that failed."""
        return [r.agent_name for r in self.results if not r.success]

    def aggregate_responses(self, separator: str = "\n\n") -> str:
        """Aggregate all successful responses into a single string."""
        return separator.join(self.get_successful_responses())


class AgentSwarm:
    """A swarm of agents that can process queries in parallel.

    This class enables multiple agents to work on the same or different queries
    simultaneously, aggregating their results for improved performance or
    consensus-based decision making.
    """

    def __init__(
        self,
        agents: list[Assistant],
        max_concurrent: int = 10,
        use_async: bool = True,
    ):
        """Initialize the AgentSwarm.

        Args:
            agents: List of Assistant instances to include in the swarm
            max_concurrent: Maximum number of concurrent agent calls
            use_async: Whether to use async parallel execution (requires aiohttp)
        """
        self.agents = agents
        self.max_concurrent = max_concurrent
        self.use_async = use_async and AIOHTTP_AVAILABLE

        if use_async and not AIOHTTP_AVAILABLE:
            print("[yellow]Warning: aiohttp not available, falling back to synchronous execution[/yellow]")

    def ask(
        self,
        query: str,
        use_commands: bool = True,
        confirm_commands: bool = False,
        instructions: Optional[str] = None,
        parallel: bool = True,
    ) -> SwarmResult:
        """Ask all agents in the swarm a question.

        Args:
            query: The query to ask all agents
            use_commands: Whether to allow function calling
            confirm_commands: Whether to confirm before executing commands
            instructions: Optional override instructions for agents
            parallel: Whether to execute in parallel (if False, runs sequentially)

        Returns:
            SwarmResult containing all agent responses
        """
        if parallel and self.use_async:
            return asyncio.run(
                self._ask_async(query, use_commands, confirm_commands, instructions)
            )
        else:
            return self._ask_sync(query, use_commands, confirm_commands, instructions)

    def _ask_sync(
        self,
        query: str,
        use_commands: bool,
        confirm_commands: bool,
        instructions: Optional[str],
    ) -> SwarmResult:
        """Synchronous execution of agent queries."""
        results = SwarmResult(query=query)

        for agent in self.agents:
            try:
                response = agent.ask(
                    query=query,
                    use_commands=use_commands,
                    confirm_commands=confirm_commands,
                    instructions=instructions,
                )
                results.results.append(
                    AgentResult(
                        agent_name=agent.name,
                        query=query,
                        response=response,
                        success=True,
                    )
                )
            except Exception as e:
                results.results.append(
                    AgentResult(
                        agent_name=agent.name,
                        query=query,
                        response="",
                        success=False,
                        error=str(e),
                    )
                )

        return results

    async def _ask_async(
        self,
        query: str,
        use_commands: bool,
        confirm_commands: bool,
        instructions: Optional[str],
    ) -> SwarmResult:
        """Asynchronous parallel execution of agent queries."""
        semaphore = asyncio.Semaphore(self.max_concurrent)

        async def _query_single_agent(agent: Assistant) -> AgentResult:
            async with semaphore:
                try:
                    loop = asyncio.get_event_loop()
                    response = await loop.run_in_executor(
                        None,
                        lambda: agent.ask(
                            query=query,
                            use_commands=use_commands,
                            confirm_commands=confirm_commands,
                            instructions=instructions,
                        ),
                    )
                    return AgentResult(
                        agent_name=agent.name,
                        query=query,
                        response=response,
                        success=True,
                    )
                except Exception as e:
                    return AgentResult(
                        agent_name=agent.name,
                        query=query,
                        response="",
                        success=False,
                        error=str(e),
                    )

        tasks = [_query_single_agent(agent) for agent in self.agents]
        results = await asyncio.gather(*tasks)

        return SwarmResult(query=query, results=list(results))

    def ask_different(
        self,
        queries: list[str],
        use_commands: bool = True,
        confirm_commands: bool = False,
        instructions: Optional[str] = None,
        parallel: bool = True,
    ) -> list[SwarmResult]:
        """Ask different questions to different agents.

        Each query is sent to all agents in the swarm.

        Args:
            queries: List of queries to ask
            use_commands: Whether to allow function calling
            confirm_commands: Whether to confirm before executing commands
            instructions: Optional override instructions for agents
            parallel: Whether to execute in parallel

        Returns:
            List of SwarmResult, one per query
        """
        results = []
        for query in queries:
            result = self.ask(
                query=query,
                use_commands=use_commands,
                confirm_commands=confirm_commands,
                instructions=instructions,
                parallel=parallel,
            )
            results.append(result)
        return results

    def consensus(
        self,
        query: str,
        use_commands: bool = True,
        confirm_commands: bool = False,
        instructions: Optional[str] = None,
        parallel: bool = True,
    ) -> str:
        """Get a consensus response from all agents.

        Aggregates responses from all agents and returns a combined answer.

        Args:
            query: The query to ask
            use_commands: Whether to allow function calling
            confirm_commands: Whether to confirm before executing commands
            instructions: Optional override instructions for agents
            parallel: Whether to execute in parallel

        Returns:
            Aggregated consensus response
        """
        result = self.ask(
            query=query,
            use_commands=use_commands,
            confirm_commands=confirm_commands,
            instructions=instructions,
            parallel=parallel,
        )

        if not result.results:
            return "No responses from agents."

        successful = result.get_successful_responses()
        if not successful:
            failed = result.get_failed_agents()
            return f"All agents failed. Failed agents: {', '.join(failed)}"

        if len(successful) == 1:
            return successful[0]

        aggregated = result.aggregate_responses()
        print(Panel(
            f"[bold]Consensus from {len(successful)} agents[/bold]\n"
            f"Failed: {len(result.get_failed_agents())}",
            title="Agent Swarm",
            border_style="green"
        ))

        return aggregated

    def best_of(
        self,
        query: str,
        evaluator: Optional[Assistant] = None,
        use_commands: bool = True,
        confirm_commands: bool = False,
        instructions: Optional[str] = None,
        parallel: bool = True,
    ) -> AgentResult:
        """Get the best response from the swarm using an evaluator agent.

        Args:
            query: The query to ask
            evaluator: Agent to evaluate and select the best response (uses first agent if None)
            use_commands: Whether to allow function calling
            confirm_commands: Whether to confirm before executing commands
            instructions: Optional override instructions for agents
            parallel: Whether to execute in parallel

        Returns:
            The best AgentResult selected by the evaluator
        """
        result = self.ask(
            query=query,
            use_commands=use_commands,
            confirm_commands=confirm_commands,
            instructions=instructions,
            parallel=parallel,
        )

        successful_results = [r for r in result.results if r.success]
        if not successful_results:
            raise RuntimeError("No successful responses to evaluate")

        if len(successful_results) == 1:
            return successful_results[0]

        evaluator = evaluator or self.agents[0]

        responses_text = "\n\n".join(
            f"[Agent: {r.agent_name}]\n{r.response}"
            for r in successful_results
        )

        eval_query = (
            f"Given the following responses to the query '{query}':\n\n"
            f"{responses_text}\n\n"
            "Select the best response and explain why. Return only the name of the best agent."
        )

        eval_response = evaluator.ask(eval_query)

        for r in successful_results:
            if r.agent_name in eval_response:
                return r

        return successful_results[0]
