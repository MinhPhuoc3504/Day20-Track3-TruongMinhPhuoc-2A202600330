"""Benchmark report rendering with richer analysis."""

from __future__ import annotations

from multi_agent_research_lab.core.schemas import BenchmarkMetrics


def render_markdown_report(metrics: list[BenchmarkMetrics]) -> str:
    """Render benchmark metrics to markdown with analysis and interpretation."""

    lines = [
        "# Benchmark Report",
        "",
        "## Summary Table",
        "",
        "| Run | Latency (s) | Cost (USD) | Quality /10 | Notes |",
        "|---|---:|---:|---:|---|",
    ]

    for item in metrics:
        cost = "N/A" if item.estimated_cost_usd is None else f"${item.estimated_cost_usd:.5f}"
        quality = "N/A" if item.quality_score is None else f"{item.quality_score:.1f}"
        lines.append(f"| {item.run_name} | {item.latency_seconds:.2f} | {cost} | {quality} | {item.notes} |")

    lines += [
        "",
        "## Quality Scoring Methodology",
        "",
        "| Component | Max Points | Description |",
        "|---|---:|---|",
        "| Answer length | 4.0 | Rewards comprehensive responses (≥300 chars for full score) |",
        "| Source count | 2.0 | 0.5 pts per source, up to 4 sources |",
        "| Analysis layer | 1.0 | +1 if analyst produced structured analysis |",
        "| Research layer | 1.0 | +1 if researcher gathered notes |",
        "| Citation coverage | 2.0 | Fraction of sources cited in answer × 2 |",
        "| **Total** | **10.0** | |",
        "",
        "## Interpretation",
        "",
        "- **Single-agent baseline**: one direct LLM call. Fast, cheap, but no structured research phase.",
        "- **Multi-agent workflow**: Supervisor routes through Researcher -> Analyst -> Writer."
        "Higher quality due to specialization; higher latency and cost due to multiple LLM calls.",
        "",
        "## When to Use Multi-Agent",
        "",
        "**Use multi-agent when:**",
        "- The task benefits from decomposition (research + analysis + writing are distinct phases).",
        "- Answer quality is more important than raw speed.",
        "- You need auditable, traceable agent steps.",
        "",
        "**Avoid multi-agent when:**",
        "- The query is simple and a single LLM call suffices.",
        "- Latency is critical (e.g., real-time chat).",
        "- Added coordination overhead exceeds quality gain.",
        "",
        "## Failure Modes Observed",
        "",
        "- **Max iterations exceeded**: Supervisor enforces `max_iterations` limit to prevent infinite loops.",
        "- **Search unavailability**: SearchClient falls back to mock data if Tavily is unreachable.",
        "- **LLM timeouts**: `tenacity` retries up to 3 times with exponential backoff.",
        "",
    ]

    return "\n".join(lines)
