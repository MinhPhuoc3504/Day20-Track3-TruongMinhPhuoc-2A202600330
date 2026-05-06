"""Tracing hooks with structured span recording.

Writes spans to an in-memory list (accessible via get_spans()) so that tests
and the CLI can inspect the trace without a remote provider.
Swap out the provider by replacing the body of trace_span.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from time import perf_counter
from typing import Any

logger = logging.getLogger(__name__)

_spans: list[dict[str, Any]] = []


def get_spans() -> list[dict[str, Any]]:
    """Return all collected spans (useful for tests and local trace export)."""
    return list(_spans)


def clear_spans() -> None:
    """Reset span buffer (call between benchmark runs)."""
    _spans.clear()


@contextmanager
def trace_span(name: str, attributes: dict[str, Any] | None = None) -> Iterator[dict[str, Any]]:
    """Context manager that records a timed span.

    Usage::

        with trace_span("researcher_llm", {"model": "claude-haiku"}) as span:
            response = llm.complete(...)
            span["tokens"] = response.output_tokens

    The span dict is mutated in-place by the caller and stored after exit.
    Swap this for LangSmith/Langfuse/OTEL by replacing the body.
    """
    started = perf_counter()
    span: dict[str, Any] = {
        "name": name,
        "attributes": dict(attributes or {}),
        "duration_seconds": None,
        "error": None,
    }
    logger.debug("trace_span START: %s attrs=%s", name, attributes)
    try:
        yield span
    except Exception as exc:
        span["error"] = str(exc)
        logger.error("trace_span ERROR in %s: %s", name, exc)
        raise
    finally:
        span["duration_seconds"] = round(perf_counter() - started, 4)
        _spans.append(span)
        logger.debug("trace_span END: %s duration=%.4fs", name, span["duration_seconds"])
