"""Static Observability page built from the per-run trace summaries in site/obs/runs/."""

import html
import json
import statistics
import sys
from pathlib import Path

import agent

RECENT = 25
TREND = 30
esc = html.escape


def load_runs(site):
    runs = []
    for path in (Path(site) / "obs" / "runs").glob("*.json"):
        try:
            run = json.loads(path.read_text(encoding="utf-8"))
            run["number"], run["duration_ms"], run["created"], run["model_turns"], run["tool_calls"]
            runs.append(run)
        except (ValueError, KeyError, OSError) as exc:
            print(f"Skipping unreadable trace {path.name}: {type(exc).__name__}", file=sys.stderr)
    return sorted(runs, key=lambda r: (r["created"], r["number"]))


def seconds(ms):
    return f"{ms / 1000:.1f}s"


def money(value):
    return f"${value:.4f}" if value < 1 else f"${value:.2f}"


def tone(bad):
    return "bad" if bad else "good"


def trend_chart(title, values, fmt, runs):
    if not values:
        return ""
    top = max(values) or 1
    bars = "".join(
        f'<a class="trend-bar" href="../q/{r["number"]}.html" title="#{r["number"]}: {esc(fmt(v))}"><i style="height:{max(v / top * 100, 3):.0f}%"></i></a>'
        for r, v in zip(runs, values))
    return f'<div class="trend"><h3>{esc(title)}</h3><div class="trend-bars">{bars}</div><p class="muted">Last {len(values)} runs, oldest on the left. Tallest: {esc(fmt(top))}.</p></div>'


def timeline(run):
    """One row of segments, in order: model turns (blue) and tool calls (green/red), width = latency."""
    items = [(t["step"], "model", f'model turn {t["step"]}' + (" (final answer)" if t["final"] else ""), t["ms"], t["ok"])
             for t in run["model_turns"]]
    items += [(t["step"], "tool", f'{t["tool"]}: {t["input"]}', t["ms"], t["ok"]) for t in run["tool_calls"]]
    items.sort(key=lambda i: (i[0], i[1] != "model"))
    total = sum(i[3] for i in items) or 1
    segs = "".join(
        f'<i class="seg {kind}{"" if ok else " fail"}" style="flex:{max(ms / total * 100, 1.5):.1f}" title="{esc(label)} · {seconds(ms)}"></i>'
        for _, kind, label, ms, ok in items)
    return f'<div class="timeline">{segs}</div>'


def run_card(run, questions):
    tools = {}
    for call in run["tool_calls"]:
        tools[call["tool"]] = tools.get(call["tool"], 0) + 1
    tool_text = ", ".join(f"{n}× {esc(name)}" for name, n in sorted(tools.items())) or "no tools"
    question = esc(questions.get(run["number"], f"Issue #{run['number']}"))
    failed = run["failures"] or run["status"] in ("error", "step_limit", "time_limit")
    rows = "".join(
        f'<tr><td>{t["step"]}</td><td>{esc(t["tool"])}</td><td>{esc(t["input"])}</td><td>{"" if t["results"] is None else t["results"]}</td>'
        f'<td>{seconds(t["ms"])}</td><td>{"✓" if t["ok"] else "✗ " + esc(t["note"])}</td></tr>' for t in run["tool_calls"])
    turns = "".join(
        f'<tr><td>{t["step"]}{" (final)" if t["final"] else ""}</td><td>{seconds(t["ms"])}</td><td>{t["tokens_in"]:,}</td>'
        f'<td>{t["tokens_out"]:,}</td><td>{money(t["cost_usd"])}</td><td>{t["retries"] or ""}</td></tr>' for t in run["model_turns"])
    return f"""<details class="case {'fail' if failed else 'pass'}"><summary>
<span class="cat">#{run["number"]}</span><span class="q">{question}</span>
<span class="verdict {'fail' if failed else ''}">{esc(agent.STATUS_LABELS.get(run["status"], run["status"]))} · {seconds(run["duration_ms"])} · {len(run["tool_calls"])} tool calls · {run["tokens_in"] + run["tokens_out"]:,} tokens · {money(run["cost_usd"])}</span></summary>
<div class="case-body">{timeline(run)}
<p class="muted"><span class="dot model"></span> model turn <span class="dot tool"></span> tool call <span class="dot fail"></span> failed · {tool_text} · {run["retries"]} retries · {esc(run["model"])}</p>
<h4>Model turns</h4><div class="tablewrap"><table class="cmp"><tr><th>Step</th><th>Latency</th><th>Tokens in</th><th>Tokens out</th><th>Est. cost</th><th>Retries</th></tr>{turns}</table></div>
<h4>Tool calls</h4><div class="tablewrap"><table class="cmp"><tr><th>Step</th><th>Tool</th><th>Input</th><th>Results</th><th>Latency</th><th>OK</th></tr>{rows or '<tr><td colspan="6">None</td></tr>'}</table></div>
<p class="muted"><a href="runs/{run["number"]}.json">Raw trace (JSON spans)</a> · <a href="../q/{run["number"]}.html">Report</a></p></div></details>"""


def render(runs, questions):
    recent = runs[-RECENT:][::-1]
    trend_runs = runs[-TREND:]
    if runs:
        durations = [r["duration_ms"] for r in runs]
        tokens = sum(r["tokens_in"] + r["tokens_out"] for r in runs)
        failed = sum(1 for r in runs if r["failures"] or r["status"] in ("error", "step_limit", "time_limit"))
        tiles = [
            f'<div class="tile"><b>{len(runs)}</b><span>traced runs</span></div>',
            f'<div class="tile"><b>{seconds(statistics.median(durations))}</b><span>median run time (max {seconds(max(durations))})</span></div>',
            f'<div class="tile"><b>{statistics.mean(len(r["tool_calls"]) for r in runs):.1f}</b><span>tool calls per run</span></div>',
            f'<div class="tile"><b>{tokens:,}</b><span>tokens in total</span></div>',
            f'<div class="tile"><b>{money(sum(r["cost_usd"] for r in runs))}</b><span>estimated cost at paid-tier prices (free tier: $0)</span></div>',
            f'<div class="tile {tone(failed)}"><b>{failed}/{len(runs)}</b><span>runs with a failure or partial answer</span></div>',
        ]
        trends = (trend_chart("Run time", [r["duration_ms"] / 1000 for r in trend_runs], lambda v: f"{v:.1f}s", trend_runs)
                  + trend_chart("Tokens per run", [r["tokens_in"] + r["tokens_out"] for r in trend_runs], lambda v: f"{v:,.0f}", trend_runs)
                  + trend_chart("Tool calls per run", [len(r["tool_calls"]) for r in trend_runs], lambda v: f"{v:.0f}", trend_runs))
        cards = "".join(run_card(r, questions) for r in recent)
        body_main = (f'<section class="tiles">{"".join(tiles)}</section><section class="card"><h2>Trends</h2><div class="trends">{trends}</div></section>'
                     f'<section class="card"><h2>Recent runs</h2><div class="cases">{cards}</div></section>')
    else:
        body_main = '<p class="card empty">No traced runs yet. The next question you ask will appear here.</p>'
    body = f"""<header class="hero"><div class="hero-inner">
<p class="eyebrow"><a href="../index.html">← Research agent</a></p>
<h1>Observability</h1>
<p>Every run is traced with OpenTelemetry: one span per issue, per model call and per tool call. This page is built from those traces.</p>
</div></header>
<main>{body_main}
<section class="card"><h2>What is recorded</h2><ul class="limits">
<li>Timings, token counts (from Gemini usage metadata), result counts, retries, status, tool names and short previews (120 characters) of the search query or status note.</li>
<li>Not recorded: API keys, full page or search-result text, or anything from people other than the repo owner. Only the owner's issues are ever processed.</li>
<li>Cost is an estimate using assumed paid-tier list prices; the free tier is not billed. Figures come from this small personal project, so treat trends as indicative.</li>
</ul><p class="muted">Raw traces live in <code>site/obs/runs/</code> in the repository and are kept with the git history. See <a href="https://github.com/PRIYANKA-SELVAM/research-agent/blob/main/RESPONSIBLE_AI.md">Responsible AI</a>.</p></section>
</main>"""
    return agent.PAGE.format(title="Observability", css="../styles.css", body=body)


def write(site, records):
    site = Path(site)
    (site / "obs").mkdir(parents=True, exist_ok=True)
    questions = {r["number"]: r["question"] for r in records}
    (site / "obs" / "index.html").write_text(render(load_runs(site), questions), encoding="utf-8")
    # Friendly alias: /observability/ redirects to /obs/.
    (site / "observability").mkdir(parents=True, exist_ok=True)
    (site / "observability" / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Observability</title>'
        '<meta http-equiv="refresh" content="0; url=../obs/index.html">'
        '<p>Redirecting to <a href="../obs/index.html">the Observability page</a>.</p>', encoding="utf-8")
