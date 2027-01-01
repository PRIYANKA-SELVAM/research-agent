import json
import tempfile
import unittest
from pathlib import Path

import agent
import observability
import telemetry
from test_agent import TOOLS, Script, text_turn, tool_turn


@unittest.skipUnless(telemetry.AVAILABLE, "opentelemetry-sdk not installed")
class TraceTests(unittest.TestCase):
    def setUp(self):
        telemetry.init({})
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        telemetry.shutdown()

    def run_issue(self, author="PRIYANKA-SELVAM", model=None):
        model = model or Script([tool_turn(("search", {"query": "a"})), text_turn("Answer [S1].")])
        return agent.process_issue(5, author, "What?", "", "PRIYANKA-SELVAM/research-agent", "SECRET-KEY-123",
                                   out=self.tmp / "out", site=self.tmp / "site", model_call=model, tools=TOOLS)

    def test_run_has_spans_for_turns_and_tools_and_is_saved(self):
        self.assertEqual(self.run_issue(), "answered")
        run = json.loads((self.tmp / "site" / "obs" / "runs" / "5.json").read_text())
        self.assertEqual(len(run["model_turns"]), 2)
        self.assertEqual(run["tool_calls"][0]["tool"], "search")
        self.assertEqual(run["tool_calls"][0]["results"], 1)
        self.assertEqual({s["name"] for s in run["spans"]}, {"issue_run", "model_turn", "tool_call"})
        self.assertFalse(run["owner_check_rejected"])
        self.assertNotIn("SECRET-KEY-123", json.dumps(run))
        self.assertIn("Observability", (self.tmp / "site" / "index.html").read_text())
        self.assertIn("traced runs", (self.tmp / "site" / "obs" / "index.html").read_text())

    def test_owner_rejection_is_recorded_but_not_published(self):
        self.assertEqual(self.run_issue(author="stranger"), "ignored")
        summary = telemetry.summarize(telemetry.collector.spans)
        self.assertTrue(summary["owner_check_rejected"])
        self.assertFalse((self.tmp / "site" / "obs").exists())

    def test_gemini_usage_and_retries_land_on_the_current_span(self):
        with telemetry.span("issue_run", **{"issue.number": 1}):
            with telemetry.span("model_turn", step=1, final=True):
                agent.record_usage({"usageMetadata": {"promptTokenCount": 1000, "candidatesTokenCount": 200, "thoughtsTokenCount": 50}})
                telemetry.annotate(llm__retries=2)
        turn = telemetry.summarize(telemetry.collector.spans)["model_turns"][0]
        self.assertEqual((turn["tokens_in"], turn["tokens_out"], turn["retries"]), (1000, 250, 2))
        self.assertAlmostEqual(turn["cost_usd"], telemetry.estimate_cost(1000, 250))

    def test_failed_model_call_marks_the_turn(self):
        self.run_issue(model=Script([agent.ModelError("boom")]))
        run = json.loads((self.tmp / "site" / "obs" / "runs" / "5.json").read_text())
        self.assertFalse(run["model_turns"][0]["ok"])
        self.assertEqual(run["failures"], 1)

    def test_page_escapes_dynamic_text(self):
        run = {"number": 1, "created": "2026-01-01T00:00:00", "duration_ms": 1000, "status": "answered", "steps": 1, "model": "m",
               "tokens_in": 1, "tokens_out": 1, "cost_usd": 0.0, "retries": 0, "failures": 1,
               "model_turns": [], "tool_calls": [{"step": 1, "tool": "t", "ms": 5, "results": 1, "ok": False,
                                                 "note": "<img src=x onerror=1>", "input": "<script>x</script>"}]}
        page = observability.render([run], {1: "<b>q</b>"})
        self.assertNotIn("<script>", page)
        self.assertNotIn("<img src=x", page)
        self.assertNotIn("<b>q</b>", page)


if __name__ == "__main__":
    unittest.main()
