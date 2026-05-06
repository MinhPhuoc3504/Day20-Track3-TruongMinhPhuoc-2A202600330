"""Critic agent: fact-checks and validates the final answer (optional bonus agent)."""

from __future__ import annotations

import logging

from multi_agent_research_lab.agents.base import BaseAgent
from multi_agent_research_lab.core.schemas import AgentName, AgentResult
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.observability.tracing import trace_span
from multi_agent_research_lab.services.llm_client import LLMClient

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """\
You are a fact-checker and quality reviewer. Your job is to review a research answer and:
1. Check if claims are supported by the provided sources
2. Identify any potential hallucinations or unsupported statements
3. Rate citation coverage (what % of key claims have a source reference)
4. Give a quality score from 0-10 with justification
Be concise and objective."""

_USER_TEMPLATE = """\
Query: {query}

Final Answer to review:
{final_answer}

Sources used:
{sources_list}

Provide your review with:
- Supported claims: list
- Unsupported/questionable claims: list
- Citation coverage: X/10 claims cited
- Overall quality score: N/10
- Recommendation: [PASS / NEEDS_REVISION]"""


class CriticAgent(BaseAgent):
    """Optional fact-checking and safety-review agent."""

    name = "critic"

    def __init__(self) -> None:
        self._llm = LLMClient()

    def run(self, state: ResearchState) -> ResearchState:
        """Validate final answer and append findings to agent_results."""

        if not state.final_answer:
            logger.warning("Critic: no final_answer to review")
            return state

        sources_list = "\n".join(
            f"[{i+1}] {s.title} — {s.url or 'no URL'}"
            for i, s in enumerate(state.sources)
        ) or "No external sources."

        system = _SYSTEM_PROMPT
        user = _USER_TEMPLATE.format(
            query=state.request.query,
            final_answer=state.final_answer,
            sources_list=sources_list,
        )

        with trace_span("critic_llm", {"model": self._llm._model}) as span:
            response = self._llm.complete(system, user)
            span["input_tokens"] = response.input_tokens
            span["output_tokens"] = response.output_tokens

        state.agent_results.append(
            AgentResult(
                agent=AgentName.CRITIC,
                content=response.content,
                metadata={
                    "input_tokens": response.input_tokens,
                    "output_tokens": response.output_tokens,
                    "cost_usd": response.cost_usd,
                },
            )
        )
        state.add_trace_event("critic_done", {"review_len": len(response.content)})
        logger.info("Critic: review complete")
        return state
