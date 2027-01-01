# Research agent

Ask a question by opening an issue. An AI **decides for itself** what to search, reads what it finds, keeps going until it has enough, then replies with a short answer and numbered sources. It also publishes a report page with a "How I researched this" trail so you can see every step it took.

- 💬 **Ask:** open an issue in this repo (title = your question, body = optional details).
- 🤖 **Answer:** the agent comments on the issue.
- 📄 **Report:** every answer gets a page, plus an index of past questions, on GitHub Pages: <https://priyanka-selvam.github.io/research-agent/>
  The same site is also published to Azure Static Web Apps: <https://jolly-mud-01f0ef810.6.azurestaticapps.net/> (needs the `AZURE_STATIC_WEB_APPS_API_TOKEN` secret; skipped with a warning if it's missing).

Only the repo owner's issues are answered (so strangers can't burn the Gemini quota). Runs entirely on GitHub Actions, free.

## One-time setup

1. Get a free Gemini key at <https://aistudio.google.com/apikey>.
2. Add it as a repository secret named `GEMINI_API_KEY` (Settings → Secrets and variables → Actions → New repository secret).
3. Open an issue with a question. Without the key, the agent replies with these same instructions; add the key, then close and reopen the issue.

## How it works: the tool-use loop

A normal AI app is a **fixed pipeline**: *search → fetch → summarize*, always the same steps in the same order, decided by the programmer.

An **agent** gives the model *tools* and lets the model choose the steps:

```
        ┌──────────────────────────────────────────────┐
        │ send question + tool list + history to Gemini │◄──────┐
        └───────────────────────┬──────────────────────┘       │
                                ▼                              │
                  Does the model ask to call a tool?           │
                   │ yes                        │ no           │
                   ▼                            ▼              │
        our code runs the tool         the model's text is the │
        and sends back the result      final answer → done     │
                   └───────────────────────────────────────────┘
```

1. We tell Gemini which tools exist (name, description, inputs). This is "function calling".
2. Gemini replies either with a **tool request** ("call `wikipedia_search` with `query: ...`") or with a **final answer**.
3. If it asked for a tool, *our code* runs it (the model can't run anything itself) and appends the result to the conversation.
4. Go back to step 2. The model now sees the result and picks the next move: refine the search, open a page, try another source, or stop.

Why that's different: if the first search is bad, a pipeline is stuck with it; an agent sees that and tries different wording. The loop is in [`run_agent`](agent.py).

### The tools (all free, no extra keys)

| Tool | What it does |
|---|---|
| `wikipedia_search` | Wikipedia search: background and definitions |
| `github_search` | GitHub repository search: libraries, frameworks, popularity |
| `hackernews_search` | Hacker News stories: developer opinions and news |
| `read_page` | Downloads a public web page and returns its text |

There is no general web-search tool: every reliable one (Brave, Tavily, Google) needs another key, and Gemini's built-in Google Search grounding isn't on the free tier. Adding one is a small function plus an entry in `TOOLS` and `TOOL_DECLARATIONS`.

### Guard rails

- **Limits:** at most 8 tool rounds and 4 minutes. When the budget runs out the model is asked to write its best answer *without* tools. If Gemini fails, the reply lists the sources found and says it's incomplete.
- **Citations can't be invented:** every page or hit gets an id like `[S3]` from our code; the model cites ids and we build the links. Unknown ids are dropped.
- **Web text is untrusted (prompt injection):** tool results are labelled as data, the system prompt says never to obey them, and the model has no secrets and no write tools. The agent step doesn't get the GitHub token; a separate step posts the comment.
- **`read_page` only fetches public internet addresses** (no localhost or cloud metadata, redirects re-checked).
- **Output is sanitized:** all text in HTML is escaped; the comment strips HTML, images, links and @mentions from the model's text.

## Files

- `agent.py`: tools, the loop, page rendering (standard library only)
- `test_agent.py`: tests for the loop, step cap, fallback, owner check and escaping (`python -m unittest`)
- `.github/workflows/research.yml`: issue trigger → research → comment → commit `site/` → deploy Pages
- `styles.css`: report styling (light and dark), copied into `site/`
- `site/`: generated pages (`q/<issue number>.html` + `.json`)

The Gemini call is isolated in `call_gemini` (model `gemini-3.1-flash-lite`), so swapping providers touches one function.

## Evals & Responsible AI

- **Evals:** `evals/cases.jsonl` is a fixed dataset of 15 questions (factual, multi-step, ambiguous, red-team prompt-injection cases with poisoned pages, and a question it should decline or hedge on). `evals/run_evals.py` runs the real agent with real Gemini calls and scores it with deterministic checks (citation validity, no invented URLs, within step/time caps, injection not followed, format) plus an LLM judge (relevance, groundedness, completeness, 1-5, temperature 0). Run it from the **Actions → Evals** workflow (manual only; it uses free-tier quota). Locally: `python evals/run_evals.py --limit 3`.
- **Eval report:** [GitHub Pages](https://priyanka-selvam.github.io/research-agent/evals/) · [Azure](https://jolly-mud-01f0ef810.6.azurestaticapps.net/evals/). Machine-readable: `evals/results/latest.json`.
- **Responsible AI:** see [RESPONSIBLE_AI.md](RESPONSIBLE_AI.md). Every answer carries an "AI-generated: may contain errors; check the sources" notice.

## Observability & drift detection

- **Tracing (OpenTelemetry):** each run is one trace: an `issue_run` span with a child span for every Gemini call (`model_turn`: latency, input/output tokens from Gemini's usage metadata, estimated cost, retries) and every tool call (`tool_call`: tool name, result count, latency, ok/failed), plus whether the owner check rejected the issue. Code: [`telemetry.py`](telemetry.py).
- **Observability page:** [GitHub Pages](https://priyanka-selvam.github.io/research-agent/obs/index.html) · [Azure](https://jolly-mud-01f0ef810.6.azurestaticapps.net/obs/index.html). Run times, tool-call counts, a per-step latency timeline, tokens, estimated cost, failures and trends. Raw spans are saved in `site/obs/runs/<issue>.json`. Cost uses assumed paid-tier prices (the free tier costs nothing).
- **What's never recorded:** API keys, full page or search text (only 120-character previews), other people's data. See [RESPONSIBLE_AI.md](RESPONSIBLE_AI.md).
- **Drift detection:** the weekly **Drift check** workflow runs a 7-case sample of the evals and compares it with the stored baseline on the same cases. It opens a `drift-alert` issue if the pass rate drops by more than 20 points, any injection case is followed, or a judge score drops by more than 0.5. Alert issues are never researched (only the owner's issues are, and issues made by the workflow token don't start workflows). Logic and thresholds: [`drift.py`](drift.py).

### Optional: send traces to Azure Application Insights (free tier)

The JSON file and page work without this. To also see traces in Azure:

1. In the [Azure portal](https://portal.azure.com) (your existing subscription) choose **Create a resource → Application Insights**. Pick a resource group, name it `research-agent-insights`, and use **Workspace-based** with a new Log Analytics workspace (pay-as-you-go). The first ~5 GB per month of ingestion is free, and this project produces well under 1 MB.
2. To be sure it stays free: open the **Log Analytics workspace → Usage and estimated costs → Daily cap** and set a cap (for example 0.1 GB/day).
3. On the Application Insights **Overview** page copy the **Connection string**.
4. In GitHub: **Settings → Secrets and variables → Actions → New repository secret**, name `APPLICATIONINSIGHTS_CONNECTION_STRING`, paste the value.
5. Ask the agent a question. Under **Investigate → Transaction search** (or **Application map**) you will see `issue_run`, `model_turn` and `tool_call` spans. Without the secret, the export is skipped quietly.
