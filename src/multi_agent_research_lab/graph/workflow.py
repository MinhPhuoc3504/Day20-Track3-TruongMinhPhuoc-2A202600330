"""LangGraph multi-agent workflow.

Graph topology:
  START → supervisor → [researcher | analyst | writer | END]
  Each worker node returns to supervisor for re-routing.
  Conditional edge reads the last entry in state.route_history.
"""

from __future__ import annotations

import logging

from langgraph.graph import END, START, StateGraph

from multi_agent_research_lab.agents.analyst import AnalystAgent
from multi_agent_research_lab.agents.researcher import ResearcherAgent
from multi_agent_research_lab.agents.supervisor import ROUTE_DONE, SupervisorAgent
from multi_agent_research_lab.agents.writer import WriterAgent
from multi_agent_research_lab.core.state import ResearchState

logger = logging.getLogger(__name__)

# LangGraph requires state as a dict; we wrap/unwrap ResearchState
_StateDict = dict


def _to_dict(state: ResearchState) -> _StateDict:
    return state.model_dump()


def _from_dict(d: _StateDict) -> ResearchState:
    return ResearchState.model_validate(d)


class MultiAgentWorkflow:
    """Builds and runs the multi-agent LangGraph workflow."""

    def __init__(self) -> None:
        self._supervisor = SupervisorAgent()
        self._researcher = ResearcherAgent()
        self._analyst = AnalystAgent()
        self._writer = WriterAgent()

    # ── Node wrappers (LangGraph nodes receive/return dicts) ──────────────

    def _supervisor_node(self, state_dict: _StateDict) -> _StateDict:
        state = _from_dict(state_dict)
        state = self._supervisor.run(state)
        return _to_dict(state)

    def _researcher_node(self, state_dict: _StateDict) -> _StateDict:
        state = _from_dict(state_dict)
        state = self._researcher.run(state)
        return _to_dict(state)

    def _analyst_node(self, state_dict: _StateDict) -> _StateDict:
        state = _from_dict(state_dict)
        state = self._analyst.run(state)
        return _to_dict(state)

    def _writer_node(self, state_dict: _StateDict) -> _StateDict:
        state = _from_dict(state_dict)
        state = self._writer.run(state)
        return _to_dict(state)

    # ── Conditional routing ───────────────────────────────────────────────

    def _route(self, state_dict: _StateDict) -> str:
        """Read last route from history and map to graph node name."""
        route_history = state_dict.get("route_history", [])
        last = route_history[-1] if route_history else ROUTE_DONE
        logger.debug("Graph routing: last_route=%s", last)
        if last == "researcher":
            return "researcher"
        if last == "analyst":
            return "analyst"
        if last == "writer":
            return "writer"
        return END

    # ── Build & run ───────────────────────────────────────────────────────

    def build(self) -> object:
        """Create and compile the LangGraph StateGraph."""

        builder: StateGraph = StateGraph(_StateDict)  # type: ignore[type-arg]

        # Register nodes
        builder.add_node("supervisor", self._supervisor_node)
        builder.add_node("researcher", self._researcher_node)
        builder.add_node("analyst", self._analyst_node)
        builder.add_node("writer", self._writer_node)

        # Entry point
        builder.add_edge(START, "supervisor")

        # Supervisor decides next node via conditional edge
        builder.add_conditional_edges(
            "supervisor",
            self._route,
            {
                "researcher": "researcher",
                "analyst": "analyst",
                "writer": "writer",
                END: END,
            },
        )

        # Each worker returns to supervisor for re-routing
        builder.add_edge("researcher", "supervisor")
        builder.add_edge("analyst", "supervisor")
        builder.add_edge("writer", "supervisor")

        return builder.compile()

    def run(self, state: ResearchState) -> ResearchState:
        """Compile and execute the graph, returning final ResearchState."""

        graph = self.build()
        logger.info("MultiAgentWorkflow: starting for query=%r", state.request.query)

        result_dict = graph.invoke(_to_dict(state))

        final_state = _from_dict(result_dict)
        logger.info(
            "MultiAgentWorkflow: done — routes=%s answer_len=%d",
            final_state.route_history,
            len(final_state.final_answer or ""),
        )
        return final_state
