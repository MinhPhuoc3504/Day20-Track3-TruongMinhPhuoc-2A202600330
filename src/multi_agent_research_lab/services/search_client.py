"""Search client abstraction for ResearcherAgent using Tavily."""

from __future__ import annotations

import logging

from multi_agent_research_lab.core.config import get_settings
from multi_agent_research_lab.core.schemas import SourceDocument

logger = logging.getLogger(__name__)


class SearchClient:
    """Tavily-backed search client with fallback mock data."""

    def __init__(self) -> None:
        settings = get_settings()
        self._api_key = settings.tavily_api_key
        self._client = None

        if self._api_key:
            try:
                from tavily import TavilyClient  # type: ignore[import-untyped]
                self._client = TavilyClient(api_key=self._api_key)
                logger.info("SearchClient: using Tavily")
            except ImportError:
                logger.warning("tavily-python not installed, falling back to mock")
        else:
            logger.warning("TAVILY_API_KEY not set, using mock search data")

    def search(self, query: str, max_results: int = 5) -> list[SourceDocument]:
        """Search for documents relevant to a query."""

        if self._client is not None:
            return self._search_tavily(query, max_results)
        return self._search_mock(query, max_results)

    def _search_tavily(self, query: str, max_results: int) -> list[SourceDocument]:
        logger.debug("Tavily search: query=%r max=%d", query, max_results)
        try:
            response = self._client.search(query=query, max_results=max_results, search_depth="advanced")
            docs = []
            for r in response.get("results", []):
                docs.append(
                    SourceDocument(
                        title=r.get("title", "Untitled"),
                        url=r.get("url"),
                        snippet=r.get("content", "")[:800],
                        metadata={"score": r.get("score", 0.0)},
                    )
                )
            logger.info("Tavily returned %d results for query %r", len(docs), query)
            return docs
        except Exception as exc:
            logger.error("Tavily search error: %s — falling back to mock", exc)
            return self._search_mock(query, max_results)

    def _search_mock(self, query: str, max_results: int) -> list[SourceDocument]:
        """Return plausible mock documents so the pipeline still runs without a real key."""
        logger.debug("Mock search: query=%r", query)
        mock_data = [
            SourceDocument(
                title="Multi-Agent Systems: An Introduction",
                url="https://example.com/multi-agent-intro",
                snippet=(
                    "Multi-agent systems (MAS) consist of multiple interacting intelligent agents. "
                    "Each agent perceives its environment and acts upon it. "
                    "Agents can cooperate, compete, or operate independently toward shared or individual goals."
                ),
            ),
            SourceDocument(
                title="LangGraph: Building Stateful Multi-Actor Applications",
                url="https://langchain-ai.github.io/langgraph/",
                snippet=(
                    "LangGraph is a library for building stateful, multi-actor applications with LLMs. "
                    "It extends LangChain by adding the ability to coordinate multiple chains (or actors) "
                    "across multiple steps of computation in a cyclic manner."
                ),
            ),
            SourceDocument(
                title="Anthropic: Building Effective Agents",
                url="https://www.anthropic.com/engineering/building-effective-agents",
                snippet=(
                    "Workflows are systems where LLMs and tools are orchestrated through predefined code paths. "
                    "Agents, in contrast, are systems where LLMs dynamically direct their own processes and tool usage. "
                    "The key insight is to match complexity to the task."
                ),
            ),
            SourceDocument(
                title="GraphRAG: Graph-Enhanced Retrieval Augmented Generation",
                url="https://example.com/graphrag",
                snippet=(
                    "GraphRAG enhances traditional RAG by using knowledge graphs to capture relationships "
                    "between entities. This allows for more nuanced retrieval and better handling of "
                    "multi-hop questions that require connecting information across documents."
                ),
            ),
            SourceDocument(
                title="Production Guardrails for LLM Agents",
                url="https://example.com/llm-guardrails",
                snippet=(
                    "Key guardrails for production LLM agents include: max_iterations limits, "
                    "timeout_seconds enforcement, input/output validation with Pydantic, "
                    "retry with exponential backoff, and comprehensive logging/tracing."
                ),
            ),
        ]
        return mock_data[:max_results]
