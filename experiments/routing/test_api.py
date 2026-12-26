"""Offline tests: python -m unittest experiments.routing.test_api"""
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from openai import APITimeoutError, NotFoundError

from app.graph import prompts
from experiments.utils import read_document

from . import api, run

ANSWER = {"summary": "Итоги", "key_points": ["Раз", "Два", "Три"], "helpful_response": "Ответ"}


def completion(content=json.dumps(ANSWER), model=api.MODEL, finish="stop"):
    choice = SimpleNamespace(finish_reason=finish, message=SimpleNamespace(content=content))
    return SimpleNamespace(id="test-id", model=model, provider="fake", usage=None, choices=[choice])


class RoutingApiTest(unittest.TestCase):
    def setUp(self):
        # Step 4.4 predates both the longer one_fact sample and the new reply length guidance.
        system = prompts.SEMANTIC.system_prompt.replace(
            "a non-empty string. Aim for 40–45 words. Use fewer if sufficient. Never exceed 60 words.",
            "a short, helpful reply of at most 60 words as a non-empty string.",
        )
        self.enterContext(patch.object(prompts, "SEMANTIC", replace(prompts.SEMANTIC, system_prompt=system)))
        one_fact = "22 декабря библиотека закрыта.\n"
        self.enterContext(patch.object(
            run, "read_document",
            side_effect=lambda path: one_fact if path.name == "one_fact.txt" else read_document(path),
        ))
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.path = Path(directory) / "report.json"
        self.repeat_path = Path(directory) / "repeat.json"
        self.enterContext(patch.object(api, "REPORT", self.path))
        self.enterContext(patch.object(api, "LOCAL_SETTINGS_REPORT", self.repeat_path))
        self.enterContext(patch.dict(os.environ, {"LLM_API_KEY": "test-key"}))
        self.sdk = self.enterContext(patch("app.models.llm_client.OpenAI"))
        self.create = self.sdk.return_value.chat.completions.create
        self.create.return_value = completion()
        self.output = self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(redirect_stderr(io.StringIO()))

    def attempts(self):
        return json.loads(self.path.read_text(encoding="utf-8"))["attempts"]

    def send(self, spent, *extra):
        return api.main(["--send", "--spent-today", str(spent), *extra])

    def test_preview_and_guards(self):
        with patch.object(api, "dotenv_values") as env:
            self.assertEqual(api.main([]), 0)
            env.assert_not_called()
        with self.assertRaises(SystemExit):
            api.main(["--send"])
        with patch.object(api, "PROMPT_SHA256", "changed"), self.assertRaises(SystemExit):
            self.send(0)
        self.assertEqual(self.send(35), 1)
        self.sdk.assert_not_called()
        self.assertFalse(self.path.exists())

    def test_one_dynamic_request_per_document(self):
        jobs = api.prepare_jobs()
        self.assertEqual([j["example"] for j in jobs], ["meeting"] * 2 + ["support"] * 4 + [None] * 4)

        def respond(**kwargs):
            attempts = self.attempts()
            self.assertEqual(attempts[-1]["status"], "pending")
            self.assertTrue(all(a["status"] == "success" for a in attempts[:-1]))
            return completion()

        self.create.side_effect = respond
        self.assertEqual(self.send(30), 0)
        self.assertEqual([a["file"] for a in self.attempts()], ["demo_meeting.txt"])
        self.assertEqual(self.send(31), 0)
        self.assertEqual(self.send(40), 0)
        self.assertEqual(self.create.call_count, 10)
        self.assertEqual(self.sdk.call_args.kwargs["max_retries"], 0)
        for job, call, attempt in zip(jobs, self.create.call_args_list, self.attempts(), strict=True):
            self.assertEqual(call.kwargs, {
                "model": api.MODEL,
                "messages": [{"role": "system", "content": job["system_prompt"]},
                             {"role": "user", "content": job["user_prompt"]}],
                "response_format": {"type": "json_object"},
                "extra_body": {"reasoning": {"effort": "none"}},
            })
            self.assertEqual(attempt["file"], job["file"])
            self.assertEqual(attempt["generation_id"], "test-id")
            self.assertEqual(attempt["result"], {
                "category": job["classification"]["category"],
                "sentiment": job["classification"]["sentiment"],
                "summary": "Итоги", "key_points": ["Раз", "Два", "Три"], "final_answer": "Ответ",
            })
        self.assertNotIn("test-key", self.output.getvalue() + self.path.read_text(encoding="utf-8"))

    def test_local_settings_preserve_prompts_and_original_report(self):
        self.assertEqual(self.send(0), 0)
        original = self.path.read_bytes()
        original_request = self.create.call_args.kwargs
        self.assertEqual(api.main(["--local-settings"]), 0)
        self.assertFalse(self.repeat_path.exists())
        self.assertEqual(self.send(1, "--local-settings", "--limit", "1"), 0)
        options = {"temperature": 0, "seed": 42, "max_tokens": 1024, "stream": False}
        self.assertEqual(self.create.call_args.kwargs, {**original_request, **options})
        self.assertEqual(self.send(2, "--local-settings", "--limit", "1"), 0)
        report = json.loads(self.repeat_path.read_text())
        self.assertEqual(report["generation"], options)
        self.assertEqual([a["file"] for a in report["attempts"]], ["demo_meeting.txt", "my_meeting.txt"])
        report["generation"]["seed"] = 43
        self.repeat_path.write_text(json.dumps(report))
        with self.assertRaises(SystemExit):
            self.send(3, "--local-settings")
        self.assertEqual(self.create.call_count, 3)
        self.assertEqual(self.path.read_bytes(), original)

    def test_repeat_finishes_batch_despite_validation_errors(self):
        long_answer = json.dumps({**ANSWER, "summary": "слово " * 41})
        self.create.side_effect = [completion("{}"), completion(long_answer)] + [completion()] * 8
        self.assertEqual(api.main(["--local-settings", "--send"]), 1)
        attempts = json.loads(self.repeat_path.read_text())["attempts"]
        self.assertEqual([a["status"] for a in attempts], ["failed"] * 2 + ["success"] * 8)
        self.assertIn("Проверки прошли 8 из 10", self.output.getvalue())
        api.main(["--local-settings", "--send"])
        self.assertEqual(self.create.call_count, 10)
        self.assertFalse(self.path.exists())

    def test_repeat_counts_both_reports_and_stops_on_api_error(self):
        self.assertEqual(self.send(0), 0)
        self.create.side_effect = APITimeoutError(request=httpx.Request("POST", api.BASE_URL))
        self.assertEqual(api.main(["--local-settings", "--send"]), 1)
        self.assertEqual(self.create.call_count, 2)
        self.create.side_effect = None
        self.assertEqual(self.send(40, "--local-settings"), 1)
        self.assertEqual(api.main(["--local-settings", "--send"]), 1)
        self.assertIn("в отчётах 4.5 и 4.6 — 2", self.output.getvalue())
        self.assertEqual(self.create.call_count, 11)

    def test_budget_and_limit(self):
        self.assertEqual(self.send(34), 0)
        self.assertEqual(self.send(35, "--limit", "2"), 0)
        self.assertEqual(self.create.call_count, 3)
        self.assertEqual(self.send(37), 0)
        self.assertEqual(self.create.call_count, 6)
        self.assertEqual(self.send(38), 1)
        self.assertEqual(self.create.call_count, 6)
        self.assertEqual(self.send(0), 0)
        self.assertEqual(self.create.call_count, 10)

    def test_timeout_stops_and_resume_skips_failed_attempt(self):
        self.assertEqual(self.send(0), 0)
        timeout = APITimeoutError(request=httpx.Request("POST", api.BASE_URL))
        self.create.side_effect = [completion(), timeout, completion()]
        self.assertEqual(self.send(1), 1)
        self.assertEqual(self.create.call_count, 3)
        failed = self.attempts()[-1]
        self.assertEqual((failed["file"], failed["status"], failed["calls"]), ("demo_support.txt", "failed", 1))
        self.assertEqual(self.send(3, "--limit", "1"), 0)
        self.assertEqual(self.attempts()[-1]["file"], "my_support.txt")

    def test_model_unavailable(self):
        response = httpx.Response(404, request=httpx.Request("POST", api.BASE_URL))
        self.create.side_effect = NotFoundError("Unavailable", response=response, body=None)
        self.assertEqual(self.send(0), 1)
        self.assertIn("HTTP 404", self.attempts()[0]["error"])
        self.assertEqual(self.create.call_count, 1)

    def test_invalid_results_stop_batch(self):
        long_answer = json.dumps({**ANSWER, "summary": "слово " * 41})
        self.assertEqual(self.send(0), 0)
        for spent, response in enumerate([completion("bad json"), completion(model="other"),
                                          completion(finish="length"), completion(long_answer)], 1):
            self.create.return_value = response
            self.assertEqual(self.send(spent), 1)
            self.assertEqual(self.create.call_count, spent + 1)
            self.assertEqual(self.attempts()[-1]["status"], "failed")
        self.assertFalse(self.attempts()[-1]["within_limits"])

    def test_interrupted_attempt_is_counted(self):
        self.create.side_effect = KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            self.send(0)
        self.assertEqual(self.attempts()[0]["status"], "pending")
        self.create.side_effect = None
        self.assertEqual(self.send(1, "--limit", "1"), 0)
        self.assertEqual(self.attempts()[-1]["file"], "my_meeting.txt")

    def test_incompatible_report_blocks_resume(self):
        self.assertEqual(self.send(0), 0)
        self.path.write_text(self.path.read_text().replace("demo_meeting", "unknown"))
        with self.assertRaises(SystemExit):
            self.send(1)
        self.assertEqual(self.create.call_count, 1)
