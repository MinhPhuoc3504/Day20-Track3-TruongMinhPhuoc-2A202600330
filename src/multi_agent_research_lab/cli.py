"""Command-line entrypoint for the lab starter."""

from __future__ import annotations

import json
import time
from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from multi_agent_research_lab.core.config import get_settings
from multi_agent_research_lab.core.errors import StudentTodoError
from multi_agent_research_lab.core.schemas import BenchmarkMetrics, ResearchQuery
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.evaluation.benchmark import run_benchmark
from multi_agent_research_lab.evaluation.report import render_markdown_report
from multi_agent_research_lab.graph.workflow import MultiAgentWorkflow
from multi_agent_research_lab.observability.logging import configure_logging
from multi_agent_research_lab.observability.tracing import trace_span
from multi_agent_research_lab.services.llm_client import LLMClient
from multi_agent_research_lab.services.storage import LocalArtifactStore

app = typer.Typer(help="Multi-Agent Research Lab CLI")
console = Console()


def _init() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)


@app.command()
def baseline(
    query: Annotated[str, typer.Option("--query", "-q", help="Research query")],
) -> None:
    """Run a single-agent baseline using a direct LLM call."""

    _init()
    request = ResearchQuery(query=query)
    state = ResearchState(request=request)

    console.print(f"[bold cyan]Single-Agent Baseline[/bold cyan] — query: {query!r}")

    llm = LLMClient()
    system = (
        "You are a research assistant. Answer the user's query thoroughly and accurately. "
        "Structure your response with clear sections. Cite general knowledge where applicable."
    )

    with trace_span("baseline_llm") as span:
        t0 = time.perf_counter()
        response = llm.complete(system, query)
        elapsed = time.perf_counter() - t0
        span["elapsed"] = elapsed

    state.final_answer = response.content
    state.add_trace_event("baseline_done", {
        "input_tokens": response.input_tokens,
        "output_tokens": response.output_tokens,
        "elapsed_seconds": elapsed,
    })

    console.print(Panel.fit(state.final_answer or "", title="Single-Agent Baseline Answer"))
    cost = response.cost_usd or 0.0
    console.print(
        f"[dim]Latency: {elapsed:.2f}s | "
        f"Tokens: {response.input_tokens}in + {response.output_tokens}out | "
        f"Cost: ${cost:.5f}[/dim]"
    )


@app.command("multi-agent")
def multi_agent(
    query: Annotated[str, typer.Option("--query", "-q", help="Research query")],
    show_trace: Annotated[bool, typer.Option("--trace/--no-trace", help="Show trace events")] = False,
) -> None:
    """Run the full multi-agent workflow (Supervisor → Researcher → Analyst → Writer)."""

    _init()
    state = ResearchState(request=ResearchQuery(query=query))
    workflow = MultiAgentWorkflow()

    console.print(f"[bold green]Multi-Agent Workflow[/bold green] — query: {query!r}")

    try:
        t0 = time.perf_counter()
        result = workflow.run(state)
        elapsed = time.perf_counter() - t0
    except StudentTodoError as exc:
        console.print(Panel.fit(str(exc), title="Expected TODO", style="yellow"))
        raise typer.Exit(code=2) from exc

    console.print(Panel.fit(result.final_answer or "No answer generated.", title="Final Answer"))

    # Summary table
    table = Table(title="Agent Execution Summary")
    table.add_column("Agent", style="cyan")
    table.add_column("Tokens In", justify="right")
    table.add_column("Tokens Out", justify="right")
    table.add_column("Cost USD", justify="right")

    total_cost = 0.0
    for r in result.agent_results:
        tin = str(r.metadata.get("input_tokens", "—"))
        tout = str(r.metadata.get("output_tokens", "—"))
        cost_val = r.metadata.get("cost_usd", 0.0) or 0.0
        total_cost += cost_val
        table.add_row(r.agent, tin, tout, f"${cost_val:.5f}")

    console.print(table)
    console.print(f"Route history: {' -> '.join(result.route_history)}")
    console.print(f"[dim]Total elapsed: {elapsed:.2f}s | Total cost: ${total_cost:.5f}[/dim]")

    if show_trace:
        console.print_json(json.dumps(result.trace, indent=2))


@app.command()
def benchmark(
    query: Annotated[str, typer.Option("--query", "-q", help="Research query")] = (
        "Research GraphRAG state-of-the-art and write a 500-word summary"
    ),
    save: Annotated[bool, typer.Option("--save/--no-save")] = True,
) -> None:
    """Run both baseline and multi-agent, compare metrics, save report."""

    _init()
    console.print(f"[bold]Benchmark[/bold] — query: {query!r}")

    # ── Baseline runner ───────────────────────────────────────────────────
    def baseline_runner(q: str) -> ResearchState:
        req = ResearchQuery(query=q)
        st = ResearchState(request=req)
        llm = LLMClient()
        system = (
            "You are a research assistant. Answer the user's query thoroughly and accurately. "
            "Structure your response with clear sections."
        )
        resp = llm.complete(system, q)
        st.final_answer = resp.content
        st.add_trace_event("baseline_done", {
            "input_tokens": resp.input_tokens,
            "output_tokens": resp.output_tokens,
            "cost_usd": resp.cost_usd,
        })
        return st

    # ── Multi-agent runner ────────────────────────────────────────────────
    def multi_runner(q: str) -> ResearchState:
        st = ResearchState(request=ResearchQuery(query=q))
        return MultiAgentWorkflow().run(st)

    console.print("Running [cyan]baseline[/cyan]...")
    baseline_state, baseline_metrics = run_benchmark("single-agent-baseline", query, baseline_runner)

    console.print("Running [green]multi-agent[/green]...")
    multi_state, multi_metrics = run_benchmark("multi-agent-workflow", query, multi_runner)

    # Compute cost from trace events / agent_results
    def _total_cost(st: ResearchState) -> float:
        total = 0.0
        for r in st.agent_results:
            total += r.metadata.get("cost_usd", 0.0) or 0.0
        for ev in st.trace:
            total += ev.get("payload", {}).get("cost_usd", 0.0) or 0.0
        return total

    baseline_metrics.estimated_cost_usd = _total_cost(baseline_state)
    multi_metrics.estimated_cost_usd = _total_cost(multi_state)

    # Simple quality heuristic: length + source coverage
    def _quality(st: ResearchState) -> float:
        answer = st.final_answer or ""
        score = min(len(answer) / 300, 5.0)          # up to 5 pts for length
        score += min(len(st.sources) * 0.5, 3.0)     # up to 3 pts for sources
        score += 1.0 if st.analysis_notes else 0.0   # 1 pt for analysis
        score += 1.0 if st.research_notes else 0.0   # 1 pt for research
        return round(min(score, 10.0), 1)

    baseline_metrics.quality_score = _quality(baseline_state)
    multi_metrics.quality_score = _quality(multi_state)
    baseline_metrics.notes = "routes: baseline"
    multi_metrics.notes = f"routes: {' -> '.join(multi_state.route_history)}"

    all_metrics: list[BenchmarkMetrics] = [baseline_metrics, multi_metrics]
    report_md = render_markdown_report(all_metrics)

    if save:
        store = LocalArtifactStore()
        path = store.write_text("benchmark_report.md", report_md)
        print(f"Report saved -> {path}")

    # Use plain print to avoid Windows cp1252 encoding issues with Unicode chars
    print(report_md)


if __name__ == "__main__":
    app()
