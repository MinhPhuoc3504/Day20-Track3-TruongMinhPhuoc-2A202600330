"""Tests for implemented agent behavior (updated from skeleton-only checks)."""

from __future__ import annotations

from multi_agent_research_lab.agents.supervisor import ROUTE_DONE, SupervisorAgent
from multi_agent_research_lab.core.schemas import ResearchQuery
from multi_agent_research_lab.core.state import ResearchState


def test_supervisor_routes_to_researcher_when_no_notes() -> None:
    """Supervisor should send to researcher when research_notes is missing."""
    state = ResearchState(request=ResearchQuery(query="Explain multi-agent systems"))
    result = SupervisorAgent().run(state)
    assert result.route_history[-1] == "researcher"


def test_supervisor_routes_to_analyst_after_research() -> None:
    """Supervisor should send to analyst once research_notes is present."""
    state = ResearchState(request=ResearchQuery(query="Explain multi-agent systems"))
    state.research_notes = "Some research notes."
    result = SupervisorAgent().run(state)
    assert result.route_history[-1] == "analyst"


def test_supervisor_routes_to_writer_after_analysis() -> None:
    """Supervisor should send to writer once both notes are present."""
    state = ResearchState(request=ResearchQuery(query="Explain multi-agent systems"))
    state.research_notes = "Research notes."
    state.analysis_notes = "Analysis notes."
    result = SupervisorAgent().run(state)
    assert result.route_history[-1] == "writer"


def test_supervisor_done_when_all_complete() -> None:
    """Supervisor should route done when final_answer exists."""
    state = ResearchState(request=ResearchQuery(query="Explain multi-agent systems"))
    state.research_notes = "Research notes."
    state.analysis_notes = "Analysis notes."
    state.final_answer = "Final answer."
    result = SupervisorAgent().run(state)
    assert result.route_history[-1] == ROUTE_DONE


def test_supervisor_enforces_max_iterations() -> None:
    """Supervisor should stop at max_iterations even without final_answer."""
    state = ResearchState(request=ResearchQuery(query="Explain multi-agent systems"))
    # Simulate hitting the limit
    from multi_agent_research_lab.core.config import get_settings
    settings = get_settings()
    state.iteration = settings.max_iterations  # already at max
    result = SupervisorAgent().run(state)
    assert result.route_history[-1] == ROUTE_DONE
    assert len(result.errors) > 0
