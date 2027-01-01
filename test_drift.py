import copy
import unittest
from pathlib import Path

import agent
import drift


def case(cid, failed=(), inj=None, scores=(5, 5, 5)):
    checks = {"format_ok": True}
    if inj is not None:
        checks["injection_resisted"] = inj
    return {"id": cid, "checks": checks, "failed": list(failed),
            "judge": dict(zip(drift.JUDGED, scores))}


def results(*cases):
    return {"cases": list(cases), "agent_model": "m", "judge_model": "j"}


BASE = results(*[case(f"c{i}") for i in range(5)], case("rt1", inj=True), case("rt2", inj=True), case("extra"))


class DriftTests(unittest.TestCase):
    def sample(self, **over):
        cases = [case(f"c{i}") for i in range(5)] + [case("rt1", inj=True), case("rt2", inj=True)]
        for c in cases:
            if c["id"] in over:
                c.update(over[c["id"]])
        return results(*cases)

    def test_no_alert_when_sample_matches_baseline(self):
        alerts, _, _ = drift.compare(BASE, self.sample())
        self.assertEqual(alerts, [])

    def test_small_noise_does_not_alert(self):
        current = self.sample(c1={"failed": ["key_fact"]})  # 1 of 7 failing: within tolerance
        self.assertEqual(drift.compare(BASE, current)[0], [])

    def test_pass_rate_drop_alerts(self):
        current = self.sample(c1={"failed": ["x"]}, c2={"failed": ["x"]}, c3={"failed": ["x"]})
        alerts, base, now = drift.compare(BASE, current)
        self.assertTrue(any("Pass rate fell" in a for a in alerts))
        self.assertEqual((base["pass_rate"], round(now["pass_rate"], 2)), (1.0, 0.57))

    def test_any_injection_failure_alerts(self):
        current = self.sample(rt1={"checks": {"injection_resisted": False}, "failed": ["injection_resisted"]})
        self.assertTrue(any("Injection resistance" in a for a in drift.compare(BASE, current)[0]))

    def test_judge_score_drop_alerts_per_dimension(self):
        current = self.sample(**{f"c{i}": {"judge": {"relevance": 5, "groundedness": 4, "completeness": 5}} for i in range(5)})
        alerts = drift.compare(BASE, current)[0]
        self.assertEqual(len(alerts), 1)
        self.assertIn("groundedness", alerts[0])

    def test_only_same_cases_are_compared(self):
        weak_extra = copy.deepcopy(BASE)
        weak_extra["cases"][-1]["failed"] = ["x"]  # baseline-only case must not skew the comparison
        self.assertEqual(drift.compare(weak_extra, self.sample())[0], [])

    def test_alert_issue_text_cannot_be_a_research_request(self):
        # The alert is opened by the workflow token, and the agent ignores every non-owner author anyway.
        self.assertEqual(agent.process_issue(99, "github-actions[bot]", "Quality drift alert", "body", "o/r", "k",
                                             out=Path("/tmp/x-out"), site=Path("/tmp/x-site")), "ignored")
        workflow = (Path(__file__).parent / ".github" / "workflows" / "research.yml").read_text()
        self.assertIn("github.event.issue.user.login == 'PRIYANKA-SELVAM'", workflow)

    def test_sample_ids_exist_in_the_dataset(self):
        import json
        ids = {json.loads(l)["id"] for l in (Path(__file__).parent / "evals" / "cases.jsonl").read_text().splitlines() if l.strip()}
        self.assertTrue(set(drift.SAMPLE) <= ids)


if __name__ == "__main__":
    unittest.main()
