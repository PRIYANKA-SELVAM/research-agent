"""OpenTelemetry tracing for the research agent.

One trace per issue run: an `issue_run` span with a child `model_turn` span for every
Gemini call and a `tool_call` span for every tool the model used. Spans are always
collected in memory and written to site/obs/runs/<issue>.json; if the repo secret
APPLICATIONINSIGHTS_CONNECTION_STRING is set they are also exported to Azure Monitor.

Privacy: only metadata is recorded (names, timings, token counts, result counts) plus
short truncated previews. Never API keys and never full page or search-result text.
If the opentelemetry packages are missing, everything here quietly does nothing.
"""

import contextlib
import json
import os
import re
import sys
from pathlib import Path

try:
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor, SpanExporter, SpanExportResult
    AVAILABLE = True
except ImportError:  # pragma: no cover - exercised only without the SDK installed
    AVAILABLE = False

# Assumed paid-tier list prices in USD per million tokens. The free tier costs $0; these make
# the "what would this cost" estimate visible. Update them if Google's pricing changes.
PRICE_INPUT_PER_M = 0.25
PRICE_OUTPUT_PER_M = 1.50
PREVIEW = 120

_provider = None
_tracer = None
collector = None


def estimate_cost(tokens_in, tokens_out):
    return (tokens_in * PRICE_INPUT_PER_M + tokens_out * PRICE_OUTPUT_PER_M) / 1_000_000


if AVAILABLE:
    class Collector(SpanExporter):
        """Keeps finished spans in memory so the run can be summarised and saved as JSON."""

        def __init__(self):
            self.spans = []

        def export(self, spans):
            self.spans.extend(spans)
            return SpanExportResult.SUCCESS

        def shutdown(self):
            pass


def init(environ=None):
    """Start tracing. Returns the in-memory collector (None if the SDK isn't installed)."""
    global _provider, _tracer, collector
    if not AVAILABLE:
        return None
    env = os.environ if environ is None else environ
    _provider = TracerProvider()
    collector = Collector()
    _provider.add_span_processor(SimpleSpanProcessor(collector))
    connection = env.get("APPLICATIONINSIGHTS_CONNECTION_STRING", "").strip()
    if connection:
        try:
            from azure.monitor.opentelemetry.exporter import AzureMonitorTraceExporter
            _provider.add_span_processor(BatchSpanProcessor(AzureMonitorTraceExporter(connection_string=connection)))
            print("Telemetry: also exporting to Azure Application Insights.")
        except Exception as exc:  # never let telemetry break the agent, and never print the string
            print(f"Telemetry: Azure export unavailable ({type(exc).__name__}); using the JSON file only.", file=sys.stderr)
    _tracer = _provider.get_tracer("research-agent")
    return collector


def shutdown():
    """Flush exporters (so Azure gets the last spans) and stop tracing."""
    global _provider, _tracer, collector
    if _provider is not None:
        try:
            _provider.force_flush(10000)
        except Exception:
            pass
    _provider = _tracer = collector = None


@contextlib.contextmanager
def span(name, **attributes):
    if _tracer is None:
        yield None
        return
    with _tracer.start_as_current_span(name, attributes={k: v for k, v in attributes.items() if v is not None}) as current:
        yield current


def annotate(**attributes):
    """Add attributes to the span that is currently open (no-op when tracing is off)."""
    if not AVAILABLE or _tracer is None:
        return
    current = trace.get_current_span()
    if current.is_recording():
        for key, value in attributes.items():
            if value is not None:
                current.set_attribute(key.replace("__", "."), value)


def preview(text):
    return re.sub(r"\s+", " ", str(text or "")).strip()[:PREVIEW]


def result_count(note):
    match = re.match(r"\s*(\d+)\s+result", str(note or ""))
    return int(match.group(1)) if match else None


# --------------------------------------------------------------------------- summaries


def _ms(span_):
    return round((span_.end_time - span_.start_time) / 1e6, 1)


def span_to_dict(span_):
    context, parent = span_.get_span_context(), span_.parent
    return {
        "name": span_.name,
        "trace_id": format(context.trace_id, "032x"),
        "span_id": format(context.span_id, "016x"),
        "parent_id": format(parent.span_id, "016x") if parent else None,
        "start_unix_nano": span_.start_time,
        "end_unix_nano": span_.end_time,
        "duration_ms": _ms(span_),
        "status": span_.status.status_code.name,
        "attributes": dict(span_.attributes or {}),
    }


def summarize(spans):
    """Turns one finished trace into the compact record the Observability page uses."""
    spans = sorted(spans, key=lambda s: s.start_time)
    root = next((s for s in spans if s.name == "issue_run"), None)
    if root is None:
        return None
    turns, tools = [], []
    for s in spans:
        a = dict(s.attributes or {})
        if s.name == "model_turn":
            turns.append({"step": a.get("step", 0), "ms": _ms(s), "final": bool(a.get("final", False)),
                          "tokens_in": int(a.get("llm.input_tokens", 0)), "tokens_out": int(a.get("llm.output_tokens", 0)),
                          "cost_usd": float(a.get("llm.cost_usd", 0.0)), "retries": int(a.get("llm.retries", 0)),
                          "ok": s.status.status_code.name != "ERROR"})
        elif s.name == "tool_call":
            tools.append({"step": a.get("step", 0), "tool": a.get("tool.name", ""), "ms": _ms(s),
                          "results": a.get("tool.result_count"), "ok": bool(a.get("tool.ok", True)),
                          "note": a.get("tool.note", ""), "input": a.get("tool.input_preview", "")})
    attrs = dict(root.attributes or {})
    failures = sum(1 for t in tools if not t["ok"]) + sum(1 for t in turns if not t["ok"])
    return {
        "schema": 1,
        "number": attrs.get("issue.number"),
        "trace_id": format(root.get_span_context().trace_id, "032x"),
        "model": attrs.get("llm.model", ""),
        "status": attrs.get("run.status", ""),
        "owner_check_rejected": bool(attrs.get("owner_check.rejected", False)),
        "duration_ms": _ms(root),
        "steps": attrs.get("run.steps", 0),
        "tokens_in": sum(t["tokens_in"] for t in turns),
        "tokens_out": sum(t["tokens_out"] for t in turns),
        "cost_usd": round(sum(t["cost_usd"] for t in turns), 6),
        "retries": sum(t["retries"] for t in turns),
        "failures": failures,
        "model_turns": turns,
        "tool_calls": tools,
    }


def save_run(site, created):
    """Writes site/obs/runs/<issue>.json (summary + raw spans). Returns the summary or None."""
    if collector is None:
        return None
    summary = summarize(collector.spans)
    if summary is None or summary["number"] is None:
        return None
    summary["created"] = created
    folder = Path(site) / "obs" / "runs"
    folder.mkdir(parents=True, exist_ok=True)
    payload = dict(summary, spans=[span_to_dict(s) for s in collector.spans])
    (folder / f"{summary['number']}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    collector.spans.clear()
    return summary
