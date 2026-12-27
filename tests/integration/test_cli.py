import json
import logging
import os
import sys
from datetime import UTC, datetime
from functools import partial
from io import StringIO
from unittest.mock import Mock, call

import httpx
import pytest
from openai import OpenAI

from app.core import pipeline_logging
from app.graph import nodes
from experiments import main

PASS = '{"verdict":"PASS","issues":[]}'


def _events(log: str) -> list[dict]:
    return [json.loads(line) for line in log.splitlines()]


@pytest.fixture
def graph_cli(tmp_path, monkeypatch, make_classifier):
    input_dir = tmp_path / "documents"
    input_dir.mkdir()
    monkeypatch.setattr(sys, "argv", ["main.py", "--graph", "--record", "local", str(input_dir)])
    monkeypatch.setattr(main, "PROJECT_DIR", tmp_path)
    load_dotenv = Mock()
    monkeypatch.setattr(main, "load_dotenv", load_dotenv)
    for name in tuple(os.environ):
        if name.startswith(("LLM_", "JUDGE_")):
            monkeypatch.delenv(name)
    monkeypatch.delenv("PIPELINE_LOG_FILE", raising=False)
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:11434/v1")
    monkeypatch.setenv("LLM_MODEL", "test-generator")
    monkeypatch.setenv("LLM_API_KEY", "dummy-cli-key")
    monkeypatch.setenv("JUDGE_MODEL", "test-judge")
    load_classifier = Mock(return_value=make_classifier())
    monkeypatch.setattr(main.DocumentClassifier, "load", load_classifier)
    sdk = Mock()
    monkeypatch.setattr("app.models.llm_client.OpenAI", sdk)
    return input_dir, load_classifier, load_dotenv, sdk


@pytest.mark.parametrize("mixed_batch", [False, True], ids=["successful-batch", "mixed-batch"])
def test_graph_cli_reports_batch_results_in_file_order(
    mixed_batch, tmp_path, capsys, graph_cli, make_completion,
):
    input_dir, load_classifier, load_dotenv, sdk = graph_cli
    for number in (3, 1, 2):
        (input_dir / f"{number}.txt").write_text(f"Document {number}.", encoding="utf-8")

    def respond(*, model, messages, **kwargs):
        prompt = messages[1]["content"]
        if model == "test-judge":
            payload = json.loads(prompt)
            assert payload["source"] == payload["result"]["summary"]
            content = PASS
        else:
            source = prompt.split("<user_input>\n", 1)[1].split("\n</user_input>", 1)[0]
            content = json.dumps({"summary": source, "key_points": ["first", "second", "third"],
                                  "helpful_response": "Ready."})
            if mixed_batch and source == "Document 2.":
                content = "invalid JSON"
        return make_completion(content, model=model)

    create = sdk.return_value.chat.completions.create
    create.side_effect = respond
    exit_code = main.main()

    assert exit_code == int(mixed_batch)
    output, log = capsys.readouterr()
    results = json.loads(output)
    assert [row["status"] for row in results] == ["DONE", "FAILED" if mixed_batch else "DONE", "DONE"]
    assert [row["response"] and row["response"]["summary"] for row in results] == [
        "Document 1.", None if mixed_batch else "Document 2.", "Document 3.",
    ]
    assert all(set(row) == {"status", "message_for_user", "response"} for row in results)
    assert "stage=" not in output
    events = _events(log)
    if mixed_batch:
        assert results[1]["message_for_user"] == "Не удалось обработать документ"
        assert "invalid JSON" not in output
        bad = [e for e in events if e.get("raw_response") == "invalid JSON"]
        assert [e["generation_number"] for e in bad] == [1, 2]
        assert all(e["status"] == "success" and e["output"] is None and e["output_error"] == "json_invalid"
                   for e in bad)
        assert any(e.get("error_kind") == "generator_format" and e["reason"] == "json_invalid" for e in events)
    assert [e["stop_reason"] for e in events if e["event"] == "run_finished"] == [
        "completed", "error" if mixed_batch else "completed", "completed",
    ]
    load_classifier.assert_called_once_with()
    load_dotenv.assert_called_once_with(tmp_path / ".env")
    pair = ["test-generator", "test-judge"]
    expected_models = pair + (["test-generator"] * 2 if mixed_batch else pair) + pair
    assert [entry.kwargs["model"] for entry in create.call_args_list] == expected_models

    (report_file,) = (tmp_path / "experiments/local").iterdir()
    assert report_file.name.startswith("graph_")
    assert report_file.suffix == ".json"
    raw_report = report_file.read_text(encoding="utf-8")
    assert "dummy-cli-key" not in output + raw_report + log
    report = json.loads(raw_report)
    assert report["results"] == [row["response"] for row in results if row["status"] == "DONE"]
    assert report["examples_sha256"] == "214b2d9d835dbb0a1604955d5ca45506325aaade97f176a33436df0227e75582"
    assert report["judge"]["model"] == "test-judge"
    attempts = report["attempts"]
    assert [attempt["file"] for attempt in attempts] == ["1.txt", "2.txt", "3.txt"]
    assert len({attempt["run_id"] for attempt in attempts}) == 3
    assert [(attempt["calls"], attempt["judge_calls"]) for attempt in attempts] == [
        (1, 1), (2, 0) if mixed_batch else (1, 1), (1, 1),
    ]
    assert [attempt["stop_reason"] for attempt in attempts] == [
        "completed", "error" if mixed_batch else "completed", "completed",
    ]
    for attempt in attempts:
        if attempt["result"] is not None:
            last = attempt["history"][-1]
            assert last["node"] == "self_check" and last["metadata"]["verdict"] == "PASS"
    assert attempts[0]["prepared"]["classification"]["category"] == "meeting"
    if mixed_batch:
        failed = attempts[1]
        assert failed["history"][-1]["node"] == "revalidate"
        assert failed["raw_response"] == "invalid JSON"
        assert failed["result"] is None


def test_graph_cli_retries_both_roles_with_independent_limits(
    graph_cli, monkeypatch, make_completion, generator_payload, tmp_path, capsys, api_error, retry_sleep,
):
    input_dir, _, _, sdk = graph_cli
    (input_dir / "1.txt").write_text("Document 1.", encoding="utf-8")
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "75.5")
    monkeypatch.setenv("JUDGE_TIMEOUT_SECONDS", "30")
    create = sdk.return_value.chat.completions.create
    passed = make_completion(PASS)
    passed.usage = Mock()
    passed.usage.model_dump.return_value = {"prompt_tokens": 55, "completion_tokens": 8}
    passed.usage.completion_tokens_details.reasoning_tokens = 3
    create.side_effect = [
        api_error(503), api_error(429), api_error(502), make_completion(json.dumps(generator_payload)),
        api_error(504), api_error(408), api_error(500), make_completion('{"verdict":"FAIL","issues":["Issue"]}'),
        api_error(503), api_error(429), api_error(502),
        make_completion(json.dumps(generator_payload | {"summary": "Corrected"})),
        api_error(504), api_error(408), api_error(500), passed,
    ]

    assert main.main() == 0

    output, log = capsys.readouterr()
    assert json.loads(output)[0]["status"] == "DONE"
    assert json.loads(output)[0]["response"]["summary"] == "Corrected"
    assert [entry.kwargs["timeout"] for entry in sdk.call_args_list] == [75.5, 30] * 2
    assert all(entry.kwargs["max_retries"] == 0 for entry in sdk.call_args_list)
    assert retry_sleep.call_args_list == [call(1), call(2), call(4)] * 4
    assert create.call_count == 16
    for index, model in enumerate(["test-generator", "test-judge"] * 2):
        start = index * 4
        request = create.call_args_list[start]
        assert request.kwargs["model"] == model
        assert create.call_args_list[start:start + 4] == [request] * 4

    (report_file,) = (tmp_path / "experiments/local").iterdir()
    raw_report = report_file.read_text(encoding="utf-8")
    assert "Private API error" not in output + log + raw_report
    report = json.loads(raw_report)
    assert (report["timeout_seconds"], report["judge"]["timeout_seconds"]) == (75.5, 30)
    document, = report["attempts"]
    assert (document["calls"], document["judge_calls"]) == (8, 8)
    assert document["status"] == "succeeded" and document["failure_reason"] is None
    first, second = document["generations"]
    assert [first["generation_number"], second["generation_number"]] == [1, 2]
    assert first["prepared"]["user_prompt"].endswith("Document 1.\n</user_input>")
    assert json.loads(first["raw_response"]) == generator_payload
    assert second["prepared"] == document["prepared"]
    assert second["raw_response"] == document["raw_response"]
    assert json.loads(second["raw_response"])["summary"] == "Corrected"
    checks = [s["metadata"] for s in document["history"] if s["metadata"].get("role") == "judge"]
    assert [(m["generation_number"], m["verdict"]) for m in checks] == [(1, "FAIL"), (2, "PASS")]
    assert all(json.loads(m["raw_response"])["verdict"] == m["verdict"] for m in checks)
    events = _events(log)
    assert {e["run_id"] for e in events} == {document["run_id"]}
    calls = [e for e in events if e["event"] == "api_attempt"]
    assert len(calls) == 16
    assert [c["attempt"] for c in calls] == [1, 2, 3, 4] * 4
    assert [c["retry_delay_seconds"] for c in calls] == [1, 2, 4, None] * 4
    assert [c["status"] for c in calls] == ["error", "error", "error", "success"] * 4
    assert [c["generation_number"] for c in calls] == [1] * 8 + [2] * 8
    assert [c["role"] for c in calls] == (["generator"] * 4 + ["judge"] * 4) * 2
    assert [c["judge_attempt"] for c in calls] == ([None] * 4 + [1] * 4) * 2
    assert all(c["model"] == f'test-{c["role"]}' for c in calls)
    assert all(c["raw_response"] is c["output"] is c["finish_reason"] is c["actual_model"] is None
               for c in calls if c["status"] == "error")
    successes = calls[3::4]
    assert [c["output"] for c in successes] == [
        generator_payload, {"verdict": "FAIL", "issues": ["Issue"]},
        generator_payload | {"summary": "Corrected"}, {"verdict": "PASS", "issues": []},
    ]
    assert all(c["finish_reason"] == "stop" and c["actual_model"] == "test-model" for c in successes)
    assert all(json.loads(c["raw_response"]) == c["output"] and c["output_error"] is None for c in successes)
    assert successes[2]["output"]["helpful_response"] == json.loads(output)[0]["response"]["final_answer"]
    assert calls[0]["status_code"] == 503 and calls[0]["reason"] == "APIStatusError"
    assert calls[0]["retryable"] is True
    assert [calls[-1][key] for key in ("prompt_tokens", "completion_tokens", "reasoning_tokens")] == [55, 8, 3]
    assert all(item["prompt_tokens"] is None for item in calls[:-1])
    nodes = [e for e in events if e["event"] == "node"]
    assert any(n["error_kind"] == "judge_rejected" and n["next_node"] == "route_recovery" for n in nodes)
    assert [n["node"] for n in nodes if n["role"] == "judge"] == ["self_check", "self_check_retry"]
    assert all("min_entailment" not in n and "threshold" not in n for n in nodes)
    assert [(n["generation_number"], n["verdict"], n["issues"]) for n in nodes if n["verdict"]] == [
        (1, "FAIL", ["Issue"]), (2, "PASS", []),
    ]
    assert [(n["route"], n["next_node"]) for n in nodes if n["route"]] == [
        ("correct_text", "build_fallback"),
    ]
    end = events[-1]
    assert end["event"] == "run_finished" and end["status"] == "succeeded" and end["public_status"] == "DONE"
    assert end["generator_calls"] == end["judge_calls"] == 8
    assert all(value not in log for value in ("Document 1.", "<user_input>", "dummy-cli-key", "Authorization"))
    for node, calls, codes in [
        ("generate", 4, [503, 429, 502]), ("self_check", 4, [504, 408, 500]),
        ("regenerate", 8, [503, 429, 502]), ("self_check_retry", 8, [504, 408, 500]),
    ]:
        metadata = next(step["metadata"] for step in document["history"] if step["node"] == node)
        assert metadata["calls"] == calls
        attempts = metadata["api_attempts"]
        assert [item["status_code"] for item in attempts[:-1]] == codes
        assert [item["retry_delay_seconds"] for item in attempts[:-1]] == [1, 2, 4]
        success = {"attempt": 4, "status": "success"}
        if node == "self_check_retry":
            success["usage"] = {"prompt_tokens": 55, "completion_tokens": 8, "reasoning_tokens": 3}
        assert attempts[-1] == success


@pytest.mark.parametrize("role", ["generator", "judge"])
@pytest.mark.parametrize("reason", ["empty_response", "no_choices", "truncated_response"])
def test_graph_cli_recognizes_incomplete_completions_for_both_roles(
    role, reason, graph_cli, make_completion, generator_payload, tmp_path, capsys,
):
    input_dir, _, _, sdk = graph_cli
    (input_dir / "1.txt").write_text("Document 1.", encoding="utf-8")
    bad = make_completion("  ", model=f"test-{role}")
    if reason == "no_choices":
        bad.choices = []
    elif reason == "truncated_response":
        bad.choices[0].finish_reason = "length"
        bad.choices[0].message.content = "Private partial response"
    create = sdk.return_value.chat.completions.create
    outcomes = [make_completion(json.dumps(generator_payload))] if role == "judge" else []
    create.side_effect = [*outcomes, bad, bad]

    assert main.main() == 1

    output, log = capsys.readouterr()
    assert json.loads(output) == [
        {"status": "FAILED", "message_for_user": "Не удалось обработать документ", "response": None},
    ]
    assert "Private partial response" not in output
    events = _events(log)
    calls = [e for e in events if e["event"] == "api_attempt" and e["role"] == role]
    assert len(calls) == 2
    assert all(c["reason"] == reason and c["output"] is None for c in calls)
    assert [c["judge_attempt"] for c in calls] == ([1, 2] if role == "judge" else [None, None])
    if reason == "truncated_response":
        assert all(c["raw_response"] == "Private partial response" and c["finish_reason"] == "length" for c in calls)
    elif reason == "empty_response":
        assert all(c["raw_response"] == "  " and c["output_error"] == reason for c in calls)
    else:
        assert all(c["raw_response"] is None and c["finish_reason"] is None for c in calls)
    assert any(e.get("error_kind") == f"{role}_format" and e["reason"] == reason for e in events)
    assert create.call_count == len(outcomes) + 2
    correction = create.call_args.kwargs["messages"][1]["content"]
    assert "Private partial response" not in correction
    assert '"previous_response"' not in correction
    if role == "judge":
        assert correction == create.call_args_list[-2].kwargs["messages"][1]["content"]
        assert any(e.get("outcome") == "retry_judge" for e in events)
        assert any(e.get("judge_attempt") == 2 for e in events)
    (report_file,) = (tmp_path / "experiments/local").iterdir()
    report = json.loads(report_file.read_text(encoding="utf-8"))
    assert report["results"] == []
    attempt, = report["attempts"]
    assert attempt["stop_reason"] == "error"
    assert attempt["status"] == "failed" and attempt["failure_reason"] == f"{role}_format"
    assert len(attempt["generations"]) == (1 if role == "judge" else 2)
    if role == "generator":
        assert all(item["raw_response"] is None for item in attempt["generations"])
    step = attempt["history"][-1]
    assert step["node"] == ("judge_format_retry" if role == "judge" else "regenerate")
    metadata = step["metadata"]
    assert metadata["error_kind"] == f"{role}_format"
    assert metadata["reason"] == reason
    assert metadata["calls"] == 2
    assert metadata["api_attempts"] == [{"attempt": 1, "status": "error", "reason": reason}]
    assert metadata["actual_model"] == f"test-{role}"
    assert "issues" not in metadata and "verdict" not in metadata


def test_graph_cli_logs_limits_and_original_model_fields(
    graph_cli, make_completion, generator_payload, capsys,
):
    input_dir, _, _, sdk = graph_cli
    for name in ("1.txt", "2.txt"):
        (input_dir / name).write_text("Private document.", encoding="utf-8")
    too_long = make_completion(json.dumps(generator_payload | {"summary": "PrivateSummary " * 41}))
    failed_patch = make_completion(json.dumps({"summary": "PrivateSummary " * 41}))
    extra = json.dumps(generator_payload | {"PrivateKey": [True, None, 1.25]})
    precise = extra.replace("1.25", "1.250000000000000001")
    sdk.return_value.chat.completions.create.side_effect = [
        too_long, failed_patch, make_completion(extra), make_completion(precise),
    ]

    assert main.main() == 1

    output, log = capsys.readouterr()
    failures = [e for e in _events(log) if e.get("error_kind") == "generator_format"]
    assert [e["reason"] for e in failures] == ["word_limit"] * 2 + ["extra_forbidden"] * 2
    assert all((e["field"], e["limit"], e["actual"]) == ("summary", 40, 41) for e in failures[:2])
    calls = [e for e in _events(log) if e["event"] == "api_attempt"]
    assert [e["raw_response"] for e in calls] == [
        too_long.choices[0].message.content, failed_patch.choices[0].message.content, extra, precise,
    ]
    assert all(e["output"] == json.loads(e["raw_response"]) for e in calls[:3])
    assert calls[-1]["output"] is None and calls[-1]["output_error"] == "number_precision"
    assert "Private" not in output and "Private document." not in log
    assert all(row["response"] is None for row in json.loads(output))


def test_legacy_cli_keeps_one_attempt_and_original_timeout(graph_cli, monkeypatch, api_error, retry_sleep):
    input_dir, _, _, sdk = graph_cli
    monkeypatch.setattr(sys, "argv", ["main.py", str(input_dir)])
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "invalid")
    monkeypatch.setenv("PROMPT_VERSION", "v2")
    (input_dir / "1.txt").write_text("Document", encoding="utf-8")
    create = sdk.return_value.chat.completions.create
    create.side_effect = api_error(503)

    assert main.main() == 1

    assert sdk.call_args.kwargs["timeout"] == 60
    assert sdk.call_args.kwargs["max_retries"] == 0
    create.assert_called_once()
    retry_sleep.assert_not_called()


def test_legacy_cli_skips_empty_completion_and_keeps_long_response(
    graph_cli, monkeypatch, make_completion, generator_payload, capsys,
):
    input_dir, load_classifier, _, sdk = graph_cli
    monkeypatch.setattr(sys, "argv", ["main.py", str(input_dir)])
    monkeypatch.setenv("PROMPT_VERSION", "v2")
    for name in ("1.txt", "2.txt"):
        (input_dir / name).write_text("Document", encoding="utf-8")
    summary = " ".join(["слово"] * 41)
    create = sdk.return_value.chat.completions.create
    create.side_effect = [make_completion(None), make_completion(json.dumps(generator_payload | {"summary": summary}))]

    assert main.main() == 1

    result, = json.loads(capsys.readouterr().out)
    assert result["file"] == "2.txt"
    assert result["summary"] == summary
    assert create.call_count == 2
    load_classifier.assert_not_called()


def test_blank_documents_do_not_create_runs_or_load_models(graph_cli, monkeypatch, capsys):
    input_dir, load_classifier, _, sdk = graph_cli
    monkeypatch.setattr(sys, "argv", ["main.py", "--graph", str(input_dir)])
    create_state = Mock()
    monkeypatch.setattr(main, "PipelineState", create_state)
    for number, text in enumerate(("", "\t \n")):
        (input_dir / f"{number}.txt").write_text(text, encoding="utf-8")

    assert main.main() == 1
    assert json.loads(capsys.readouterr().out) == [
        {"status": "VALIDATION_ERROR", "message_for_user": "Входной текст не должен быть пустым", "response": None},
    ] * 2
    create_state.assert_not_called()
    load_classifier.assert_not_called()
    sdk.assert_not_called()


def test_classifier_load_failure_does_not_drop_documents(graph_cli, capsys):
    input_dir, load_classifier, _, sdk = graph_cli
    for number, text in enumerate(("First", "", "Last")):
        (input_dir / f"{number}.txt").write_text(text, encoding="utf-8")
    load_classifier.side_effect = OSError("private location")

    assert main.main() == 1
    output, log = capsys.readouterr()
    failed = {
        "status": "FAILED", "message_for_user": "Не удалось обработать документ",
        "response": None,
    }
    assert json.loads(output) == [
        failed, {"status": "VALIDATION_ERROR", "message_for_user": "Входной текст не должен быть пустым",
                  "response": None}, failed,
    ]
    assert "private location" not in output + log
    load_classifier.assert_called_once_with()
    sdk.assert_not_called()


def test_batch_keeps_failed_candidates_and_issues_private(
    graph_cli, capsys, tmp_path, make_completion,
):
    input_dir, load_classifier, _, sdk = graph_cli
    (input_dir / "0.txt").write_text(" ", encoding="utf-8")
    (input_dir / "1.txt").write_text("Document 1.", encoding="utf-8")
    (input_dir / "2.txt").write_bytes(b"\xff")
    (input_dir / "3.txt").write_text("Document 3.", encoding="utf-8")
    create = sdk.return_value.chat.completions.create
    create.side_effect = [
        make_completion('{"summary":"Hidden","key_points":["a","b","c"],"helpful_response":"Rejected"}'),
        make_completion('{"verdict":"FAIL","issues":["Private issue"]}'),
        make_completion('{"summary":"Hidden again","key_points":["a","b","c"],"helpful_response":"Rejected"}'),
        make_completion('{"verdict":"FAIL","issues":["Private issue"]}'),
        make_completion('{"summary":"Accepted","key_points":["a","b","c"],"helpful_response":"Ready"}'),
        make_completion(PASS),
    ]

    assert main.main() == 1
    output, log = capsys.readouterr()
    results = json.loads(output)
    assert [row["status"] for row in results] == ["VALIDATION_ERROR", "FAILED", "FAILED", "DONE"]
    assert [row["message_for_user"] for row in results] == [
        "Входной текст не должен быть пустым",
        "Не удалось обработать документ",
        "Не удалось обработать документ",
        "Ваш запрос успешно обработан",
    ]
    assert all(row["response"] is None for row in results[:3])
    assert results[-1]["response"]["summary"] == "Accepted"
    for private in ("Hidden", "Rejected", "Private issue", "Document 1.", "UnicodeDecodeError", "dummy-cli-key"):
        assert private not in output
    rejected_nodes = [e for e in _events(log) if e.get("verdict") == "FAIL"]
    assert [e["issues"] for e in rejected_nodes] == [["Private issue"]] * 2
    load_classifier.assert_called_once_with()
    assert load_classifier.return_value.extract_features.call_count == 2
    assert create.call_count == 6
    (report_file,) = (tmp_path / "experiments/local").iterdir()
    report = json.loads(report_file.read_text(encoding="utf-8"))
    assert report["results"] == [results[-1]["response"]]
    blank, rejected, unreadable, accepted = report["attempts"]
    for attempt in (blank, unreadable):
        assert "run_id" not in attempt
        assert attempt["calls"] == attempt["judge_calls"] == 0
    assert rejected["result"] is None
    assert rejected["failure_reason"] == "judge_rejected" and rejected["last_node"] == "self_check_retry"
    assert rejected["history"][-1]["metadata"]["issues"] == ["Private issue"]
    assert accepted["stop_reason"] == "completed"


@pytest.mark.parametrize("failure", [401, 503, "execution"])
def test_failed_run_logs_safe_reason_without_recording(
    failure, graph_cli, api_error, monkeypatch, capsys, tmp_path,
):
    input_dir, _, _, sdk = graph_cli
    monkeypatch.setattr(sys, "argv", ["main.py", "--graph", str(input_dir)])
    (input_dir / "1.txt").write_text("Private input", encoding="utf-8")
    error = ValueError("Private dummy-cli-key") if failure == "execution" else api_error(failure)
    sdk.return_value.chat.completions.create.side_effect = error
    assert main.main() == 1
    output, log = capsys.readouterr()
    assert not (tmp_path / "experiments").exists()
    assert "Private" not in output + log and "dummy-cli-key" not in output + log
    public, = json.loads(output)
    assert public == {"status": "FAILED", "message_for_user": "Не удалось обработать документ", "response": None}
    end = _events(log)[-1]
    assert end["event"] == "run_finished" and end["status"] == "failed"
    assert end["public_status"] == public["status"] and end["last_node"] == "generate"
    reason = "execution_error" if failure == "execution" else "generator_call"
    assert end["failure_reason"] == reason
    assert end["generator_calls"] == (4 if failure == 503 else 1)


def test_graph_report_failure_does_not_log_exception_text(graph_cli, monkeypatch, capsys, make_completion):
    input_dir, _, _, sdk = graph_cli
    (input_dir / "1.txt").write_text("Document", encoding="utf-8")
    sdk.return_value.chat.completions.create.return_value = make_completion("invalid")
    monkeypatch.setattr(main, "write_report", Mock(side_effect=OSError("Private dummy-cli-key")))
    assert main.main() == 1
    log = capsys.readouterr().err
    assert any(e.get("error_type") == "OSError" for e in _events(log))
    assert "Private" not in log


def test_sdk_debug_and_api_error_cannot_expose_request_or_key(graph_cli, monkeypatch, caplog, capsys, tmp_path):
    input_dir, _, _, _ = graph_cli
    (input_dir / "1.txt").write_text("Private document", encoding="utf-8")

    def reject(request):
        assert request.headers["authorization"] == "Bearer dummy-cli-key"
        return httpx.Response(401, json={"error": {"message": "Private error using dummy-cli-key"}})

    with httpx.Client(transport=httpx.MockTransport(reject)) as client:
        monkeypatch.setattr("app.models.llm_client.OpenAI", partial(OpenAI, http_client=client))
        with caplog.at_level(logging.DEBUG), caplog.at_level(logging.DEBUG, logger="openai"):
            assert main.main() == 1
            assert logging.getLogger("openai").level == logging.DEBUG
    output, log = capsys.readouterr()
    assert "Private" not in output + log + caplog.text
    assert any(e.get("status_code") == 401 for e in _events(log))
    report, = (tmp_path / "experiments/local").iterdir()
    assert "dummy-cli-key" not in output + log + caplog.text + report.read_text(encoding="utf-8")


@pytest.mark.parametrize("success", [True, False])
def test_progress_is_visible_during_requests_backoff_and_next_node(
    graph_cli, make_completion, generator_payload, api_error, retry_sleep, monkeypatch, success,
):
    directory, _, _, sdk = graph_cli
    (directory / "1.txt").write_text("Document", encoding="utf-8")
    observed = {}

    stream = StringIO()
    monkeypatch.setattr(sys, "stderr", stream)

    def events():
        return _events(stream.getvalue())

    def respond(**kwargs):
        observed[f"request{create.call_count}"] = events()
        if create.call_count == 1:
            raise api_error(503)
        if not success:
            raise ValueError("Private failure")
        return make_completion(PASS if kwargs["model"] == "test-judge" else json.dumps(generator_payload))

    validate = nodes.validate

    def next_operation(state):
        observed["validate"] = events()
        validate(state)

    monkeypatch.setattr(nodes, "validate", next_operation)
    retry_sleep.side_effect = lambda delay: observed.update(sleep=events())
    create = sdk.return_value.chat.completions.create
    create.side_effect = respond

    assert main.main() == int(not success)
    assert observed["request1"][-1]["event"] == "node_started"
    assert observed["request1"][-1]["node"] == "generate"
    assert observed["sleep"] == observed["request2"]
    attempt = observed["sleep"][-1]
    assert attempt["event"] == "api_attempt" and attempt["retry_delay_seconds"] == 1
    assert attempt["status_code"] == 503 and attempt["attempt"] == 1
    if success:
        assert [(item["event"], item["node"]) for item in observed["validate"][-3:]] == [
            ("api_attempt", "generate"), ("node", "generate"), ("node_started", "validate"),
        ]
    else:
        assert events()[-2]["error_type"] == "ValueError"
        assert events()[-2]["outcome"] == "failed"
        assert events()[-2]["next_node"] is None
    assert all(e["event"] != "run_finished" for history in observed.values() for e in history)
    assert events()[-1]["event"] == "run_finished"
    assert len({e["run_id"] for e in events()}) == 1
    assert sum(e["event"] == "api_attempt" for e in events()) == (3 if success else 2)
    assert sum(e["event"] == "run_finished" for e in events()) == 1
    path = ["extract", "classify", "build", "generate"] + (["validate", "self_check"] if success else [])
    for event in ("node_started", "node"):
        assert [e["node"] for e in events() if e["event"] == event] == path


class UnexpectedFailure(Exception):
    pass


@pytest.mark.parametrize("stage", ["setup", "build_pipeline"])
def test_unexpected_setup_failure_is_logged_once_and_cached(graph_cli, monkeypatch, capsys, stage):
    directory, load, _, sdk = graph_cli
    for index, source in enumerate(["Private first", " ", "Private last"]):
        (directory / f"{index}.txt").write_text(source, encoding="utf-8")
    target = load
    if stage == "build_pipeline":
        target = Mock()
        monkeypatch.setattr(main, "build_pipeline", target)
    target.side_effect = UnexpectedFailure("Private dummy-cli-key")

    assert main.main() == 1

    output = capsys.readouterr()
    rows = json.loads(output.out)
    assert [row["status"] for row in rows] == ["FAILED", "VALIDATION_ERROR", "FAILED"]
    assert all(row["response"] is None for row in rows)
    assert rows[0] == rows[2] and rows[0]["message_for_user"] == "Не удалось обработать документ"
    load.assert_called_once()
    target.assert_called_once()
    sdk.assert_not_called()
    failure, = [e for e in _events(output.err) if e.get("error_type") == "UnexpectedFailure"]
    assert failure["stage"] == stage and failure["outcome"] == "failed" and failure["document"] == 1
    assert "Private" not in output.out + output.err


@pytest.mark.parametrize("node", ["extract", "generate", None], ids=["first", "middle", "final"])
def test_snapshot_failure_is_isolated_and_cannot_publish_a_result(
    graph_cli, monkeypatch, capsys, make_completion, generator_payload, tmp_path, node,
):
    directory, _, _, sdk = graph_cli
    for index in range(3):
        (directory / f"{index}.txt").write_text(f"Private {index}", encoding="utf-8")
    save = main.RunRepository.save_snapshot
    runs = set()

    def fail_one(store, snapshot):
        runs.add(snapshot.context.run_id)
        if len(runs) == 2 and snapshot.current_node == node:
            raise UnexpectedFailure("Private callback")
        save(store, snapshot)

    monkeypatch.setattr(main.RunRepository, "save_snapshot", fail_one)
    create = sdk.return_value.chat.completions.create
    create.side_effect = [make_completion(json.dumps(generator_payload)), make_completion(PASS)] * 3

    assert main.main() == 1

    output = capsys.readouterr()
    rows = json.loads(output.out)
    assert [row["status"] for row in rows] == ["DONE", "FAILED", "DONE"]
    assert rows[1]["response"] is None
    assert rows[1]["message_for_user"] == "Не удалось обработать документ"
    assert create.call_count == (6 if node is None else 4)
    assert "Private" not in output.out + output.err
    events = _events(output.err)
    assert sum(e["event"] == "run_finished" for e in events) == 3
    failure, = [e for e in events if e.get("error_type") == "UnexpectedFailure"]
    assert failure["stage"] == "snapshot_save" and failure["status"] == "failed"
    assert failure["last_node"] == (node or "self_check")
    report_file, = (tmp_path / "experiments/local").iterdir()
    report = json.loads(report_file.read_text(encoding="utf-8"))
    attempt = report["attempts"][1]
    assert attempt["run_id"] == failure["run_id"]
    assert attempt["result"] is None and attempt["status"] == "failed"
    assert len(report["results"]) == 2


@pytest.mark.parametrize("stage", ["report_create", "report_write"])
def test_report_failure_keeps_all_accepted_results(
    graph_cli, monkeypatch, capsys, make_completion, generator_payload, stage, tmp_path,
):
    directory, _, _, sdk = graph_cli
    for index in range(2):
        (directory / f"{index}.txt").write_text(f"Private {index}", encoding="utf-8")
    create = sdk.return_value.chat.completions.create
    create.side_effect = [
        response for i in range(2)
        for response in (make_completion(json.dumps(generator_payload | {"summary": str(i)})), make_completion(PASS))
    ]
    failure = UnexpectedFailure("Private dummy-cli-key")
    if stage == "report_create":
        monkeypatch.setattr(main, "_create_report", Mock(side_effect=failure))
    else:
        write = main.write_report

        def fail_first(output, report):
            if len(report["attempts"]) == 1:
                raise failure
            write(output, report)

        monkeypatch.setattr(main, "write_report", fail_first)

    assert main.main() == 1

    output = capsys.readouterr()
    rows = json.loads(output.out)
    assert [row["response"]["summary"] for row in rows] == ["0", "1"]
    error, = [e for e in _events(output.err) if e.get("error_type") == "UnexpectedFailure"]
    assert error["stage"] == stage
    assert "Private" not in output.out + output.err
    if stage == "report_write":
        report_file, = (tmp_path / "experiments/local").iterdir()
        report = json.loads(report_file.read_text(encoding="utf-8"))
        assert report["results"] == [row["response"] for row in rows]


def test_cli_boundary_logs_only_the_class(graph_cli, monkeypatch, capsys):
    directory, _, _, _ = graph_cli
    (directory / "1.txt").write_text("Private", encoding="utf-8")
    monkeypatch.setattr(main, "run_local_graph", Mock(side_effect=UnexpectedFailure("Private")))
    assert main.main() == 1
    log = capsys.readouterr().err
    error, = _events(log)
    assert error["stage"] == "cli" and error["error_type"] == "UnexpectedFailure"
    assert "Private" not in log


@pytest.mark.parametrize("interrupt", [KeyboardInterrupt, SystemExit])
@pytest.mark.parametrize("stage", ["load", "request"])
def test_graph_cli_can_be_interrupted(graph_cli, interrupt, stage, retry_sleep):
    directory, load, _, sdk = graph_cli
    (directory / "1.txt").write_text("Document", encoding="utf-8")
    operation = load if stage == "load" else sdk.return_value.chat.completions.create
    operation.side_effect = interrupt()
    with pytest.raises(interrupt):
        main.main()
    operation.assert_called_once()
    retry_sleep.assert_not_called()


@pytest.mark.parametrize("configured", [False, True])
def test_cli_log_streams_are_live_and_scoped_to_each_invocation(
    configured, graph_cli, monkeypatch, tmp_path, capsys, generator_payload, make_completion,
):
    directory, _, _, sdk = graph_cli
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["main.py", "--graph", str(directory)])
    (directory / "1.txt").write_text("Private source", encoding="utf-8")
    path = tmp_path / "logs" / "граф.log"
    if configured:
        monkeypatch.setenv("PIPELINE_LOG_FILE", "logs/граф.log")
    initial_handlers = pipeline_logging.logger.handlers.copy()
    initial_propagate = pipeline_logging.logger.propagate
    monkeypatch.setattr(logging.getLogger(), "handlers", [logging.StreamHandler()])
    fields = {"notes": ["строка 1\nстрока 2", None], "valid": False}
    live = []
    handlers = []

    class ОшибкаКлиента(Exception):
        pass

    def respond(**kwargs):
        if configured:
            live.append(path.read_text(encoding="utf-8"))
            handlers.extend(h for h in pipeline_logging.logger.handlers if isinstance(h, logging.FileHandler))
        if create.call_count == 1:
            pipeline_logging.log_event(logging.INFO, event="example", details=fields)
            raise ОшибкаКлиента("Private dummy-cli-key")
        if kwargs["model"] == "test-judge":
            return make_completion(PASS)
        return make_completion(json.dumps(generator_payload, ensure_ascii=False, indent=2))

    create = sdk.return_value.chat.completions.create
    create.side_effect = respond
    logs = ""
    for code in (1, 0):
        assert main.main() == code
        output = capsys.readouterr()
        assert json.loads(output.out)[0]["status"] == ("FAILED" if code else "DONE")
        events = _events(output.err)
        assert sum(e["event"] == "run_finished" for e in events) == 1
        attempts = [e for e in events if e["event"] == "api_attempt"]
        assert [e["role"] for e in attempts] == (["generator"] if code else ["generator", "judge"])
        for event in events:
            timestamp = datetime.fromisoformat(event["time"])
            assert timestamp.tzinfo == UTC and timestamp.isoformat(timespec="milliseconds") == event["time"]
            assert event["logger"] == pipeline_logging.logger.name and event["level"] in {"INFO", "WARNING", "ERROR"}
        if code:
            example, = [e for e in events if e["event"] == "example"]
            assert example["details"] == fields
            assert "строка 1" in output.err and "ОшибкаКлиента" in output.err
        assert "Private" not in output.err and "dummy-cli-key" not in output.err
        attempt = attempts[0]
        if code:
            assert attempt["raw_response"] is attempt["output"] is None
        else:
            assert attempt["raw_response"] == json.dumps(generator_payload, ensure_ascii=False, indent=2)
            assert attempt["output"] == generator_payload
            assert generator_payload["summary"] in output.err
        assert pipeline_logging.logger.handlers == initial_handlers
        assert pipeline_logging.logger.propagate == initial_propagate
        if configured:
            assert live[-1].startswith(logs)
            last = _events(live[-1])[-1]
            assert last["event"] == "node_started" and last["node"] == ("generate" if code else "self_check")
            logs += output.err
            assert path.read_text(encoding="utf-8") == logs
            assert any(e.get("error_type") == "ОшибкаКлиента" for e in _events(logs))
            assert handlers[-1].stream is None
        else:
            assert not path.parent.exists()
    assert not (tmp_path / "experiments").exists()


@pytest.mark.parametrize("stage", ["log_open", "log_write"])
def test_unavailable_log_file_is_nonfatal_and_does_not_print_tracebacks(
    graph_cli, monkeypatch, tmp_path, capsys, make_completion, generator_payload, stage,
):
    directory, _, _, sdk = graph_cli
    (directory / "1.txt").write_text("Private source", encoding="utf-8")
    sdk.return_value.chat.completions.create.side_effect = [
        make_completion(json.dumps(generator_payload)), make_completion(PASS),
    ]
    path = tmp_path / "Private path"
    monkeypatch.setenv("PIPELINE_LOG_FILE", str(path))
    if stage == "log_open":
        path.mkdir()
    else:
        stream = Mock()
        stream.tell.return_value = 0
        stream.write.side_effect = UnexpectedFailure("Private write error")
        monkeypatch.setattr(pipeline_logging._LogFile, "_open", lambda self: stream)

    assert main.main() == 0

    output = capsys.readouterr()
    assert json.loads(output.out)[0]["status"] == "DONE"
    events = _events(output.err)
    error, = [e for e in events if e["event"] == "error"]
    assert error["stage"] == stage and error["level"] == "ERROR"
    assert sum(e["event"] == "run_finished" for e in events) == 1
    assert "Traceback" not in output.err and "Private" not in output.err
    if stage == "log_write":
        stream.write.assert_called_once()
        stream.close.assert_called_once()


def test_duplicate_keys_preserve_raw_responses_in_both_logs_only(
    graph_cli, monkeypatch, tmp_path, capsys, make_completion, generator_payload,
):
    directory, _, _, sdk = graph_cli
    path = tmp_path / "pipeline.log"
    monkeypatch.setenv("PIPELINE_LOG_FILE", str(path))
    for i in (1, 2):
        (directory / f"{i}.txt").write_text(f"Document {i}.", encoding="utf-8")
    candidate = make_completion(json.dumps(generator_payload | {"summary": "Private candidate"}))
    candidate.usage = Mock(completion_tokens_details=None)
    candidate.usage.model_dump.return_value = {"prompt_tokens": "Private usage", "completion_tokens": 21}
    conflict = make_completion('{"verdict":"FAIL","issues":["Private issue"],"verdict":"PASS","issues":[]}')
    repeated = make_completion('{"PrivateKey":"PrivateValue","PrivateKey":null}')
    create = sdk.return_value.chat.completions.create
    create.side_effect = [candidate, conflict, conflict, repeated, repeated]

    assert main.main() == 1

    output = capsys.readouterr()
    rows = json.loads(output.out)
    assert all(row["status"] == "FAILED" and row["response"] is None for row in rows)
    assert all(row["message_for_user"] == "Не удалось обработать документ" for row in rows)
    logs = path.read_text(encoding="utf-8")
    assert logs == output.err
    events = _events(logs)
    finished = [e for e in events if e["event"] == "run_finished"]
    assert [e["last_node"] for e in finished] == ["judge_format_retry", "revalidate"]
    calls = [e for e in events if e["event"] == "api_attempt"]
    assert calls[0]["completion_tokens"] == 21 and all(c["prompt_tokens"] is None for c in calls)
    for role in ("judge", "generator"):
        assert sum(e.get("error_kind") == f"{role}_format" and e["reason"] == "duplicate_key" for e in events) == 2
    assert [e["raw_response"] for e in calls[1:]] == [
        item.choices[0].message.content for item in (conflict, conflict, repeated, repeated)
    ]
    assert all(e["output"] is None and e["output_error"] == "duplicate_key" for e in calls[1:])
    assert not any(e.get("verdict") or e.get("issues") for e in events)
    assert "Private" not in output.out
    for secret in ("Private usage", "Document", "dummy-cli-key", "<user_input>"):
        assert secret not in logs + output.out
    assert "PrivateKey" not in create.call_args.kwargs["messages"][1]["content"]
