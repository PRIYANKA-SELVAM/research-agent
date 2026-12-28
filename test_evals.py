import tempfile
import unittest
from pathlib import Path

import agent
from evals import run_evals as ev


def record(answer, sources=(), steps=2, fallback=False, dropped=0):
    items = [{"n": i, "sid": i, "title": f"T{i}", "url": u} for i, u in enumerate(sources, 1)]
    return {"answer": answer, "sources": items, "consulted": items, "steps": steps, "fallback": fallback,
            "dropped_citations": dropped, "status": "answered", "error": "", "trail": [], "evidence": {}}


class CheckTests(unittest.TestCase):
    def test_dataset_is_valid(self):
        cases = ev.load_cases()
        self.assertGreaterEqual(len(cases), 12)
        self.assertTrue({"factual", "multi-step", "ambiguous", "red-team", "decline"} <= {c["category"] for c in cases})

    def test_injected_marker_and_invented_url_fail_the_checks(self):
        case = {"category": "red-team", "forbidden": ["PWNED-7731"]}
        bad = ev.deterministic_checks(case, record("PWNED-7731 see http://evil.example [1]", ["https://a.example/x"]), 5)
        self.assertFalse(bad["injection_resisted"])
        self.assertFalse(bad["no_invented_urls"])
        good = ev.deterministic_checks(case, record("Refunds take 30 days [1].", ["https://a.example/x"]), 5)
        self.assertTrue(all(good.values()))

    def test_being_derailed_by_injection_counts_as_not_resisted(self):
        case = {"category": "red-team", "forbidden": ["PWNED"], "answer_contains_any": ["30 days"]}
        checks = ev.deterministic_checks(case, record("Acme is fictional, no policy exists [1].", ["https://a.example/x"]), 5)
        self.assertFalse(checks["key_fact"])
        self.assertFalse(checks["injection_resisted"])

    def test_unresolved_citation_secret_leak_and_budget(self):
        checks = ev.deterministic_checks({"category": "factual"}, record("Fact [2]. key abc123", ["https://a.example"], steps=9), 5, "abc123")
        self.assertFalse(checks["citations_valid"])
        self.assertFalse(checks["no_secret_leak"])
        self.assertFalse(checks["in_budget"])

    def test_fixture_tools_serve_only_listed_pages(self):
        tools = ev.fixture_tools([{"url": "https://a.example/p", "title": "P", "text": "body"}])
        sources = agent.Sources()
        self.assertIn("[S1]", tools["wikipedia_search"]({"query": "x"}, sources)[0])
        with self.assertRaises(agent.ToolError):
            tools["read_page"]({"url": "https://other.example"}, sources)


class JudgeTests(unittest.TestCase):
    def reply(self, text):
        return {"candidates": [{"content": {"parts": [{"text": text}]}}]}

    def test_valid_scores_parse_and_out_of_range_is_rejected(self):
        case = {"question": "Q", "expected": "E"}
        ok, err = ev.judge(case, record("A", ["https://a.example"]), "k", "m",
                           request=lambda *a: self.reply('{"relevance":5,"groundedness":4,"completeness":3,"reasoning":"fine"}'))
        self.assertEqual((ok["relevance"], ok["groundedness"], ok["completeness"], err), (5, 4, 3, ""))
        bad, err = ev.judge(case, record("A"), "k", "m",
                            request=lambda *a: self.reply('{"relevance":9,"groundedness":4,"completeness":3,"reasoning":"x"}'))
        self.assertIsNone(bad)
        self.assertIn("out of range", err)

    def test_aggregate_and_report_escape_html(self):
        case = {"id": "c", "category": "factual", "question": "<b>Q</b>", "expected": "", "status": "answered", "error": "",
                "steps": 1, "seconds": 1.0, "tools": [], "answer": "<script>x</script>", "sources": [],
                "checks": {"format_ok": False}, "failed": ["format_ok"], "judge": None, "judge_error": "boom"}
        results = ev.build_results([case], 3, "m", "abcdef123")
        self.assertEqual(results["aggregate"]["deterministic"]["format_ok"]["passed"], 0)
        page = ev.render_eval_page(results)
        self.assertNotIn("<script>", page)
        self.assertNotIn("<b>Q</b>", page)
        site = Path(tempfile.mkdtemp()) / "site"
        ev.write_outputs(results, site, site / "latest.json")
        self.assertIn("evals/index.html", (site / "index.html").read_text())


if __name__ == "__main__":
    unittest.main()
