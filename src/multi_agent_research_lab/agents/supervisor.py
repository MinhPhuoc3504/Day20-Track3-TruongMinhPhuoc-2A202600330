"""Supervisor / router agent.

Routing policy:
  1. If no research_notes → route to researcher
  2. If research_notes but no analysis_notes → route to analyst
  3. If both notes but no final_answer → route to writer
  4. If final_answer exists OR max_iterations reached → done
"""

from __future__ import annotations

import logging

from multi_agent_research_lab.agents.base import BaseAgent
from multi_agent_research_lab.core.config import get_settings
from multi_agent_research_lab.core.state import ResearchState

logger = logging.getLogger(__name__)

ROUTE_RESEARCHER = "researcher"
ROUTE_ANALYST = "analyst"
ROUTE_WRITER = "writer"
ROUTE_DONE = "done"


class SupervisorAgent(BaseAgent):
    """Decides which worker should run next and when to stop."""

    name = "supervisor"

    def __init__(self) -> None:
        self._max_iterations = get_settings().max_iterations

    def run(self, state: ResearchState) -> ResearchState:
        """Update state.route_history with the next route."""

        # Hard stop: prevent infinite loops
        if state.iteration >= self._max_iterations:
            logger.warning("Supervisor: max_iterations=%d reached, forcing done", self._max_iterations)
            state.record_route(ROUTE_DONE)
            state.errors.append(f"Max iterations ({self._max_iterations}) reached — stopping.")
            state.add_trace_event("supervisor_route", {"next": ROUTE_DONE, "reason": "max_iterations"})
            return state

        # Determine next step based on what's missing
        if not state.research_notes:
            next_route = ROUTE_RESEARCHER
            reason = "research_notes missing"
        elif not state.analysis_notes:
            next_route = ROUTE_ANALYST
            reason = "analysis_notes missing"
        elif not state.final_answer:
            next_route = ROUTE_WRITER
            reason = "final_answer missing"
        else:
            next_route = ROUTE_DONE
            reason = "all outputs complete"

        logger.info("Supervisor → %s (reason: %s)", next_route, reason)
        state.record_route(next_route)
        state.add_trace_event("supervisor_route", {"next": next_route, "reason": reason})
        return state
