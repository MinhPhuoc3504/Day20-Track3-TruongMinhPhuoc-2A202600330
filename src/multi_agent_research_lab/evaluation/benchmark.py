"""Benchmark runner: measures latency, cost, quality, citation coverage, and failure rate."""

from __future__ import annotations

import logging
from time import perf_counter
from typing import Callable

from multi_agent_research_lab.core.schemas import BenchmarkMetrics
from multi_agent_research_lab.core.state import ResearchState

logger = logging.getLogger(__name__)

Runner = Callable[[str], ResearchState]


def _estimate_citation_coverage(state: ResearchState) -> float:
    """Fraction of source URLs referenced in the final answer (heuristic)."""
    if not state.sources or not state.final_answer:
        return 0.0
    cited = sum(
        1 for i, _ in enumerate(state.sources)
        if f"[{i+1}]" in (state.final_answer or "")
    )
    return cited / len(state.sources)


def _count_total_tokens(state: ResearchState) -> tuple[int, int]:
    """Sum input/output tokens across all agent_results."""
    total_in = sum(r.metadata.get("input_tokens", 0) or 0 for r in state.agent_results)
    total_out = sum(r.metadata.get("output_tokens", 0) or 0 for r in state.agent_results)
    return total_in, total_out


def run_benchmark(
    run_name: str,
    query: str,
    runner: Runner,
) -> tuple[ResearchState, BenchmarkMetrics]:
    """Execute runner, measure latency, cost, quality, citation coverage, and failure rate."""

    logger.info("Benchmark starting: %s | query=%r", run_name, query)
    started = perf_counter()
    failed = False

    try:
        state = runner(query)
    except Exception as exc:
        logger.error("Benchmark runner failed: %s — %s", run_name, exc)
        from multi_agent_research_lab.core.schemas import ResearchQuery
        state = ResearchState(request=ResearchQuery(query=query))
        state.errors.append(str(exc))
        failed = True

    latency = perf_counter() - started

    # Cost: sum across agent_results
    total_cost = sum(r.metadata.get("cost_usd", 0.0) or 0.0 for r in state.agent_results)

    # Citation coverage
    citation_cov = _estimate_citation_coverage(state)

    # Token counts
    total_in, total_out = _count_total_tokens(state)

    # Quality heuristic (0-10 scale)
    if failed or not state.final_answer:
        quality = 0.0
    else:
        length_score = min(len(state.final_answer) / 300, 4.0)   # 0-4 pts
        source_score = min(len(state.sources) * 0.5, 2.0)        # 0-2 pts
        analysis_score = 1.0 if state.analysis_notes else 0.0    # 0-1 pt
        research_score = 1.0 if state.research_notes else 0.0    # 0-1 pt
        citation_score = citation_cov * 2.0                       # 0-2 pts
        quality = round(min(length_score + source_score + analysis_score + research_score + citation_score, 10.0), 1)

    failure_indicator = "FAILED" if failed else "OK"
    notes = (
        f"status={failure_indicator} | "
        f"routes={'>'.join(state.route_history) if state.route_history else 'direct'} | "
        f"sources={len(state.sources)} | "
        f"citation_cov={citation_cov:.0%} | "
        f"tokens={total_in}in+{total_out}out"
    )

    metrics = BenchmarkMetrics(
        run_name=run_name,
        latency_seconds=round(latency, 3),
        estimated_cost_usd=round(total_cost, 6) if total_cost else None,
        quality_score=quality,
        notes=notes,
    )

    logger.info(
        "Benchmark done: %s | latency=%.2fs quality=%.1f cost=$%.5f",
        run_name,
        latency,
        quality,
        total_cost,
    )
    return state, metrics
