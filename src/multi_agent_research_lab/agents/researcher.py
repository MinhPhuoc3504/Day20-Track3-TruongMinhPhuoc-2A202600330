"""Researcher agent: searches web, captures sources, writes concise research notes."""

from __future__ import annotations

import logging

from multi_agent_research_lab.agents.base import BaseAgent
from multi_agent_research_lab.core.schemas import AgentName, AgentResult
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.observability.tracing import trace_span
from multi_agent_research_lab.services.llm_client import LLMClient
from multi_agent_research_lab.services.search_client import SearchClient

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """\
You are a research specialist. Your job is to synthesize web search results into concise, \
factual research notes. Write in a structured bullet format. Include source references where \
relevant. Do not invent facts — only use the provided search snippets. Be thorough but concise \
(300-500 words). Target audience: {audience}."""

_USER_TEMPLATE = """\
Research query: {query}

Search results:
{results_text}

Write structured research notes summarizing the key facts, findings, and relevant context from \
these search results. Number the key points and note which source each comes from."""


class ResearcherAgent(BaseAgent):
    """Collects sources and creates concise research notes."""

    name = "researcher"

    def __init__(self) -> None:
        self._llm = LLMClient()
        self._search = SearchClient()

    def run(self, state: ResearchState) -> ResearchState:
        """Populate state.sources and state.research_notes."""

        query = state.request.query
        max_sources = state.request.max_sources

        with trace_span("researcher_search", {"query": query}) as span:
            sources = self._search.search(query, max_results=max_sources)
            state.sources = sources
            span["source_count"] = len(sources)
            logger.info("Researcher: found %d sources", len(sources))

        results_text = "\n\n".join(
            f"[{i+1}] {s.title}\nURL: {s.url or 'N/A'}\n{s.snippet}"
            for i, s in enumerate(sources)
        )

        system = _SYSTEM_PROMPT.format(audience=state.request.audience)
        user = _USER_TEMPLATE.format(query=query, results_text=results_text)

        with trace_span("researcher_llm", {"model": self._llm._model}) as span:
            response = self._llm.complete(system, user)
            span["input_tokens"] = response.input_tokens
            span["output_tokens"] = response.output_tokens

        state.research_notes = response.content
        state.agent_results.append(
            AgentResult(
                agent=AgentName.RESEARCHER,
                content=response.content,
                metadata={
                    "source_count": len(sources),
                    "input_tokens": response.input_tokens,
                    "output_tokens": response.output_tokens,
                    "cost_usd": response.cost_usd,
                },
            )
        )
        state.add_trace_event("researcher_done", {"notes_len": len(response.content)})
        logger.info("Researcher: research_notes written (%d chars)", len(response.content))
        return state
