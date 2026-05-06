"""Analyst agent: turns research notes into structured insights and analysis."""

from __future__ import annotations

import logging

from multi_agent_research_lab.agents.base import BaseAgent
from multi_agent_research_lab.core.schemas import AgentName, AgentResult
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.observability.tracing import trace_span
from multi_agent_research_lab.services.llm_client import LLMClient

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """\
You are a critical analyst. Your job is to take research notes and extract structured insights. \
Identify: (1) key claims and their strength of evidence, (2) conflicting viewpoints or gaps, \
(3) practical implications. Flag any weak or unsupported claims. Be objective and precise. \
Target audience: {audience}."""

_USER_TEMPLATE = """\
Original query: {query}

Research notes:
{research_notes}

Provide a structured analysis with these sections:
## Key Claims & Evidence
## Conflicting Viewpoints / Gaps
## Practical Implications
## Confidence Assessment (High/Medium/Low for overall research quality)"""


class AnalystAgent(BaseAgent):
    """Turns research notes into structured insights."""

    name = "analyst"

    def __init__(self) -> None:
        self._llm = LLMClient()

    def run(self, state: ResearchState) -> ResearchState:
        """Populate state.analysis_notes."""

        if not state.research_notes:
            logger.warning("Analyst: no research_notes found, analysis will be minimal")
            state.analysis_notes = "No research notes available for analysis."
            return state

        system = _SYSTEM_PROMPT.format(audience=state.request.audience)
        user = _USER_TEMPLATE.format(
            query=state.request.query,
            research_notes=state.research_notes,
        )

        with trace_span("analyst_llm", {"model": self._llm._model}) as span:
            response = self._llm.complete(system, user)
            span["input_tokens"] = response.input_tokens
            span["output_tokens"] = response.output_tokens

        state.analysis_notes = response.content
        state.agent_results.append(
            AgentResult(
                agent=AgentName.ANALYST,
                content=response.content,
                metadata={
                    "input_tokens": response.input_tokens,
                    "output_tokens": response.output_tokens,
                    "cost_usd": response.cost_usd,
                },
            )
        )
        state.add_trace_event("analyst_done", {"analysis_len": len(response.content)})
        logger.info("Analyst: analysis_notes written (%d chars)", len(response.content))
        return state
