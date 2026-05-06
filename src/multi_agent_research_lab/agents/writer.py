"""Writer agent: produces final answer from research and analysis notes."""

from __future__ import annotations

import logging

from multi_agent_research_lab.agents.base import BaseAgent
from multi_agent_research_lab.core.schemas import AgentName, AgentResult
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.observability.tracing import trace_span
from multi_agent_research_lab.services.llm_client import LLMClient

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """\
You are a skilled technical writer. Your job is to synthesize research notes and analysis into \
a clear, well-structured final response. Write for the specified audience. Use citations by \
referencing source numbers (e.g., [1], [2]). Keep the response focused, accurate, and \
approximately 400-600 words. End with a "Sources" section listing the references used."""

_USER_TEMPLATE = """\
Query: {query}

Research Notes:
{research_notes}

Analysis:
{analysis_notes}

Sources available:
{sources_list}

Write a comprehensive, well-cited response to the query. Target audience: {audience}."""


class WriterAgent(BaseAgent):
    """Produces final answer from research and analysis notes."""

    name = "writer"

    def __init__(self) -> None:
        self._llm = LLMClient()

    def run(self, state: ResearchState) -> ResearchState:
        """Populate state.final_answer."""

        sources_list = "\n".join(
            f"[{i+1}] {s.title} — {s.url or 'no URL'}"
            for i, s in enumerate(state.sources)
        ) or "No external sources available."

        system = _SYSTEM_PROMPT
        user = _USER_TEMPLATE.format(
            query=state.request.query,
            research_notes=state.research_notes or "No research notes.",
            analysis_notes=state.analysis_notes or "No analysis.",
            sources_list=sources_list,
            audience=state.request.audience,
        )

        with trace_span("writer_llm", {"model": self._llm._model}) as span:
            response = self._llm.complete(system, user)
            span["input_tokens"] = response.input_tokens
            span["output_tokens"] = response.output_tokens

        state.final_answer = response.content
        state.agent_results.append(
            AgentResult(
                agent=AgentName.WRITER,
                content=response.content,
                metadata={
                    "input_tokens": response.input_tokens,
                    "output_tokens": response.output_tokens,
                    "cost_usd": response.cost_usd,
                },
            )
        )
        state.add_trace_event("writer_done", {"answer_len": len(response.content)})
        logger.info("Writer: final_answer written (%d chars)", len(response.content))
        return state
