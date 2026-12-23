"""Offline tests: python -m unittest experiments.self_check.test_nli_replay"""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from .nli_replay import graph_responses, judge_outcome


class JudgeReplayTest(unittest.TestCase):
    def test_graph_report(self):
        check = dict(node="self_check", duration_ms=100, metadata={"min_entailment": 0.5})
        routed = dict(check, next_node="judge")
        rejected = dict(node="judge", duration_ms=111, metadata={"verdict": "FAIL"})
        retry = dict(check, node="self_check_retry", next_node="judge_retry")
        cases = [
            ([routed, dict(node="judge", duration_ms=42, metadata={"verdict": "FAIL"})], "FAIL", 42),
            ([routed, dict(node="judge", duration_ms=7, error="timeout",
                           metadata={"error_kind": "judge_call"})], "judge_call", 7),
            ([routed, dict(node="judge", duration_ms=2, error="failed")], "judge_error", 2),
            ([dict(check, next_node="END")], "skipped", 0),
            ([dict(check, next_node=None, error="NLI failed")], "self_check_error", 0),
            ([dict(check, next_node="END", metadata={"verdict": "PASS"})], "PASS", 100),
            ([dict(check, error="invalid JSON", metadata={"error_kind": "judge_format"})], "judge_format", 100),
            ([routed, rejected, retry, dict(node="judge_retry", duration_ms=17, metadata={"verdict": "PASS"})],
             "PASS", 17),
            ([dict(retry, next_node="END")], "skipped", 0),
        ]
        folder = Path(self.enterContext(TemporaryDirectory()))
        report, review = folder / "report.json", folder / "review.tsv"
        attempts = [
            dict(file=f"{i}.txt", history=history, prepared={"user_prompt": "Текст\n<user_input>\nА\n</user_input>"},
                 result=dict(summary="А", key_points=["А", "Б", "В"], category="other",
                             sentiment="neutral", final_answer="Ответ"))
            for i, (history, _, _) in enumerate(cases)
        ]
        for attempt in attempts[-2:]:
            original = attempt["prepared"]
            corrected = {"user_prompt": original["user_prompt"] + '\n\n{"reason":"retry"}'}
            attempt["prepared"] = corrected
            attempt["generations"] = [{"prepared": original}, {"prepared": corrected}]
        # Older corrective runs only saved the final prompt.
        del attempts[-1]["generations"]
        report.write_text(json.dumps({"attempts": attempts}), encoding="utf-8")
        review.write_text("file\thuman\n" + "".join(f"{i}.txt\tPASS\n" for i in range(len(cases))), encoding="utf-8")
        rows = list(graph_responses(report, review))
        self.assertEqual([row[1] for row in rows], ["А"] * len(cases))
        outcomes = [row[-2:] for row in rows]
        self.assertEqual(outcomes, [(status, ms) for _, status, ms in cases])

    def test_missing_judge_is_not_a_skip(self):
        with self.assertRaisesRegex(ValueError, "doc"):
            judge_outcome([{"node": "self_check", "next_node": "judge"}], "doc")
        with self.assertRaisesRegex(ValueError, "doc"):
            judge_outcome([{"node": "judge", "metadata": {"verdict": "FAIL"}, "duration_ms": 1},
                           {"node": "self_check_retry", "next_node": "judge_retry"}], "doc")

    def test_failed_recheck_does_not_reuse_first_verdict(self):
        first = dict(node="judge", metadata={"verdict": "FAIL"}, duration_ms=1)
        last = dict(node="judge_retry", error="failed", duration_ms=2)
        for reason in ("judge_format", "judge_call"):
            history = [first, dict(last, metadata={"error_kind": reason})]
            self.assertEqual(judge_outcome(history, "doc"), (reason, 2))
