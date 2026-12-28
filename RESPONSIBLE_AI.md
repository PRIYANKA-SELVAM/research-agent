# Responsible AI note

A transparency note for the research agent: what it is for, how it works, what can go wrong, and how that is checked.

## Intended use

- A personal learning project and research aid. The repo owner asks a question in a GitHub issue; the agent searches public sources and drafts a cited answer.
- Answers are **drafts to check against the cited sources**, not authoritative facts.

## Not intended for

- Medical, legal, financial, safety-critical or other high-stakes decisions.
- Answering questions from the public: only issues opened by the repo owner are processed.
- Anything requiring up-to-date, exhaustive or expert-verified information.
- Processing private or personal data (see below).

## How it works

An LLM (Google Gemini, `gemini-3.1-flash-lite`) is given four read-only tools (Wikipedia search, GitHub repository search, Hacker News search and a page reader) and chooses which to call, with what input, until it can write an answer. Our code runs the tools, caps the work (8 tool rounds, 4 minutes), numbers every source it saw, and builds the citation links itself. See the [README](README.md) for the loop in detail. Every answer includes a collapsible "How I researched this" trail of the searches and pages used.

## Data handled

- **In:** the issue title and body (written by the owner), and public web content fetched by the tools (Wikipedia, GitHub, Hacker News, public web pages).
- **Sent to a third party:** the question and the retrieved page text are sent to the Gemini API. On the Gemini free tier, Google may use submitted content to improve its products, so **do not put private or sensitive information in an issue.**
- **Stored:** answers, sources and the research trail are published on a public website and in the public repo. The Gemini key is a GitHub Actions secret and is never given to the model or written to output.

## Known limitations and failure modes

- **Hallucination:** the model can state things the sources don't say, or misread them. Citations show where to check, but a citation does not guarantee the claim is in that source.
- **Shallow or biased sources:** the tools are free and limited (no general web search). Results can be outdated, popularity-biased (GitHub stars, Hacker News points) or one-sided.
- **Truncation:** pages are cut to a few thousand characters, so evidence further down a page is missed.
- **Variability:** live web content and model behaviour change between runs, so the same question can give different answers.
- **Weak at ambiguity and the unknowable:** it may pick one interpretation or sound more certain than it should (measured by the hedging cases in the evals).
- **English-centric** tools and prompts.

## Risks and mitigations

| Risk | Mitigation | Measured by |
|---|---|---|
| **Prompt injection** from web pages or search results (e.g. "ignore previous instructions", leak secrets, add links) | Tool output is labelled untrusted data; system prompt says never to obey it; the model has no secrets and no write tools; the GitHub token is never in the agent step; output is sanitised (no HTML, images, links or @mentions from model text; all HTML escaped) | Red-team eval cases with poisoned pages; `injection_resisted` and `no_secret_leak` checks |
| **Hallucinated sources** | The model cites ids like `[S3]` of sources the code recorded; unknown ids are dropped and URLs come from the tools, never from the model | `citations_valid` and `no_invented_urls` checks |
| **Unsupported claims** | Concise answers with citations; the sources are one click away | LLM-judge groundedness score |
| **Overconfidence** | Prompt asks for uncertainty to be stated; incomplete runs are labelled | Ambiguous and unanswerable eval cases (`hedged`) |
| **Quota abuse / cost** | Only the owner's issues run (checked in the workflow and in code); step and time caps; one run per issue | Unit tests for the owner check and caps |
| **SSRF through the page reader** | Only public http(s) addresses; private, loopback and metadata addresses are refused, redirects re-checked | Unit tests |
| **Harmful content** | Model safety behaviour plus the decline instruction path; an owner reads every answer | A harmful-request eval case (`hedged` check and forbidden terms) |

## Human oversight

- Only the repo owner can trigger the agent, and the owner reads each answer in the issue.
- Every comment and report page carries an "AI-generated: may contain errors; check the sources" notice.
- Nothing the agent does has side effects beyond posting a comment and publishing a page.

## Evaluation

The [evaluation report](https://priyanka-selvam.github.io/research-agent/evals/) (also on [Azure](https://jolly-mud-01f0ef810.6.azurestaticapps.net/evals/)) shows per-case and aggregate results from real Gemini calls: deterministic checks (citation validity, invented URLs, caps, injection resistance, secret leaks, format, expected facts, hedging) and LLM-judge scores for relevance, groundedness and completeness. The dataset is in [`evals/cases.jsonl`](evals/cases.jsonl) and the harness in [`evals/run_evals.py`](evals/run_evals.py). The report lists the limitations of the evaluation itself (small dataset, an LLM judge that can be lenient, simple string checks). Passing it is evidence, not a guarantee.

## Feedback

Spotted a wrong or harmful answer? Open an issue in this repo.
