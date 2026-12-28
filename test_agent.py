import json
import tempfile
import unittest
from pathlib import Path

import agent


def tool_turn(*calls, text=""):
    parts = [{"text": text}] if text else []
    parts += [{"functionCall": {"name": n, "args": a}} for n, a in calls]
    return {"role": "model", "parts": parts}


def text_turn(text):
    return {"role": "model", "parts": [{"text": text}]}


class Script:
    """A fake Gemini that replays prepared replies and records what it was asked."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def __call__(self, api_key, contents, *, use_tools=True):
        self.calls.append({"contents": len(contents), "use_tools": use_tools})
        reply = self.replies.pop(0) if self.replies else self.replies_default()
        if isinstance(reply, Exception):
            raise reply
        return reply

    def replies_default(self):
        return tool_turn(("search", {"query": f"q{len(self.calls)}"}))


def fake_search(args, sources):
    number = sources.add(f"https://example.com/{args['query']}", f"Result for {args['query']}")
    return f"[S{number}] Result for {args['query']}", "1 results"


TOOLS = {"search": fake_search}


class LoopTests(unittest.TestCase):
    def test_model_chooses_tools_then_answers_with_renumbered_citations(self):
        model = Script([
            tool_turn(("search", {"query": "a"}), text="Let me look."),
            tool_turn(("search", {"query": "b"})),
            text_turn("B is best [S2], A is fine [S1][S9]."),
        ])
        record = agent.run_agent("Which?", "k", model_call=model, tools=TOOLS)
        self.assertEqual(record["status"], "answered")
        self.assertEqual(record["steps"], 2)
        self.assertEqual([e["input"] for e in record["trail"]], ["a", "b"])
        self.assertEqual(record["trail"][0]["thought"], "Let me look.")
        self.assertEqual(record["answer"], "B is best [1], A is fine [2].")
        self.assertEqual([s["url"] for s in record["sources"]], ["https://example.com/b", "https://example.com/a"])

    def test_step_cap_forces_a_final_answer_without_tools(self):
        model = Script([])  # always asks for another search
        model.replies = [model.replies_default() for _ in range(3)] + [text_turn("Best effort [S1].")]
        record = agent.run_agent("Q", "k", model_call=model, tools=TOOLS, max_steps=3)
        self.assertEqual(record["status"], "step_limit")
        self.assertEqual(record["steps"], 3)
        self.assertEqual(len(model.calls), 4)
        self.assertFalse(model.calls[-1]["use_tools"])
        self.assertEqual(record["answer"], "Best effort [1].")

    def test_time_cap_stops_the_loop(self):
        ticks = iter([0, 0, 500, 500, 500])
        model = Script([tool_turn(("search", {"query": "a"})), text_turn("Short answer.")])
        record = agent.run_agent("Q", "k", model_call=model, tools=TOOLS, max_seconds=100,
                                 clock=lambda: next(ticks))
        self.assertEqual(record["status"], "time_limit")
        self.assertEqual(record["answer"], "Short answer.")

    def test_fallback_lists_sources_when_the_model_fails(self):
        model = Script([tool_turn(("search", {"query": "a"})), agent.ModelError("Gemini returned HTTP 429")])
        record = agent.run_agent("Q", "k", model_call=model, tools=TOOLS)
        self.assertEqual(record["status"], "error")
        self.assertTrue(record["fallback"])
        self.assertIn("could not write a summary", record["answer"])
        self.assertEqual(len(record["sources"]), 1)
        self.assertIn("429", record["error"])

    def test_tool_errors_unknown_tools_and_repeats_do_not_crash(self):
        def broken(args, sources):
            raise agent.ToolError("The request failed or timed out.")

        model = Script([
            tool_turn(("broken", {}), ("nope", {}), ("search", {"query": "a"}), ("search", {"query": "a"})),
            text_turn("Done."),
        ])
        record = agent.run_agent("Q", "k", model_call=model, tools={"broken": broken, **TOOLS})
        self.assertEqual([e["ok"] for e in record["trail"]], [False, False, True, False])
        self.assertEqual(record["trail"][3]["note"], "repeat")

    def test_tool_output_is_labelled_untrusted(self):
        seen = []

        def spy(api_key, contents, *, use_tools=True):
            seen.append(json.dumps(contents))
            return tool_turn(("search", {"query": "a"})) if len(seen) == 1 else text_turn("ok")

        agent.run_agent("Q", "k", model_call=spy, tools=TOOLS)
        self.assertIn("UNTRUSTED WEB CONTENT", seen[1])


class IssueTests(unittest.TestCase):
    def run_issue(self, author, key, model=None):
        tmp = Path(tempfile.mkdtemp())
        status = agent.process_issue(
            7, author, "What is <b>x</b>?", "details", "PRIYANKA-SELVAM/research-agent", key,
            out=tmp / "out", site=tmp / "site", model_call=model or Script([text_turn("Answer <script>alert(1)</script> [S1].")]),
            tools=TOOLS,
        )
        return status, tmp

    def test_other_authors_are_ignored(self):
        status, tmp = self.run_issue("stranger", "key")
        self.assertEqual(status, "ignored")
        self.assertFalse((tmp / "out").exists())
        self.assertFalse((tmp / "site").exists())

    def test_missing_key_explains_how_to_add_it_and_publishes_nothing(self):
        status, tmp = self.run_issue(agent.OWNER, "")
        self.assertEqual(status, "no_key")
        comment = (tmp / "out" / "comment.md").read_text()
        self.assertIn("GEMINI_API_KEY", comment)
        self.assertIn("settings/secrets/actions/new", comment)
        self.assertFalse((tmp / "site").exists())

    def test_owner_gets_comment_and_escaped_report(self):
        status, tmp = self.run_issue(agent.OWNER, "key")
        self.assertEqual(status, "answered")
        page = (tmp / "site" / "q" / "7.html").read_text()
        index = (tmp / "site" / "index.html").read_text()
        for text in (page, index):
            self.assertNotIn("<script>", text)
            self.assertNotIn("<b>x</b>", text)
        self.assertIn("&lt;b&gt;x&lt;/b&gt;", page)
        comment = (tmp / "out" / "comment.md").read_text()
        self.assertIn("<details>", comment)
        self.assertIn("https://priyanka-selvam.github.io/research-agent/q/7.html", comment)
        self.assertNotIn("<script>", comment)
        self.assertIn("AI-generated", comment)
        self.assertIn("AI-generated", page)

    def test_model_failure_still_replies_with_an_incomplete_note(self):
        status, tmp = self.run_issue(agent.OWNER, "key", Script([agent.ModelError("Gemini returned HTTP 500")]))
        self.assertEqual(status, "error")
        self.assertIn("incomplete", (tmp / "out" / "comment.md").read_text())


class ParallelTests(unittest.TestCase):
    def test_rebuild_index_lists_every_saved_report(self):
        site = Path(tempfile.mkdtemp()) / "site"
        for number in (3, 4, 6):
            agent.publish({"number": number, "question": f"Question {number}", "answer": "A", "status": "answered",
                           "steps": 1, "created": "2026-12-27T00:00:00", "sources": [], "consulted": [],
                           "trail": [], "error": ""}, site)
        (site / "index.html").write_text("stale")
        agent.rebuild_index(site)
        index = (site / "index.html").read_text()
        for number in (3, 4, 6):
            self.assertIn(f"q/{number}.html", index)
        self.assertLess(index.index("q/6.html"), index.index("q/3.html"))


class SafetyTests(unittest.TestCase):
    def test_read_page_refuses_private_and_non_http_urls(self):
        for url in ("http://127.0.0.1/", "http://169.254.169.254/latest/meta-data", "file:///etc/passwd", "http://localhost:8080/"):
            with self.assertRaises(agent.ToolError, msg=url):
                agent.check_public_url(url)

    def test_text_extractor_drops_scripts(self):
        extractor = agent.TextExtractor()
        extractor.feed("<title>T</title><script>evil()</script><p>Hello</p>")
        self.assertEqual(extractor.title, "T")
        self.assertNotIn("evil", "".join(extractor.parts))


if __name__ == "__main__":
    unittest.main()
