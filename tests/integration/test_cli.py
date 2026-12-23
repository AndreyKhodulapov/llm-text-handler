import json
import logging
import os
import sys
from functools import partial
from unittest.mock import Mock, call

import httpx
import pytest
from openai import OpenAI

import main


@pytest.fixture
def graph_cli(tmp_path, monkeypatch, make_classifier, graph_threshold):
    input_dir = tmp_path / "documents"
    input_dir.mkdir()
    monkeypatch.setattr(sys, "argv", ["main.py", "--graph", "--record", "local", str(input_dir)])
    monkeypatch.setattr(main, "PROJECT_DIR", tmp_path)
    load_dotenv = Mock()
    monkeypatch.setattr(main, "load_dotenv", load_dotenv)
    for name in tuple(os.environ):
        if name.startswith(("LLM_", "JUDGE_")):
            monkeypatch.delenv(name)
    monkeypatch.delenv("PIPELINE_DEBUG", raising=False)
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:11434/v1")
    monkeypatch.setenv("LLM_MODEL", "test-generator")
    monkeypatch.setenv("LLM_API_KEY", "dummy-cli-key")
    monkeypatch.setenv("JUDGE_MODEL", "test-judge")
    classifier = make_classifier()
    classifier.entailment.side_effect = lambda source, claim: 0.4 if source == "Document 1." else 0.9
    load_classifier = Mock(return_value=classifier)
    monkeypatch.setattr(main.DocumentClassifier, "load", load_classifier)
    sdk = Mock()
    monkeypatch.setattr("llm_client.OpenAI", sdk)
    return input_dir, load_classifier, load_dotenv, sdk


@pytest.mark.parametrize("mixed_batch", [False, True], ids=["successful-batch", "mixed-batch"])
def test_graph_cli_reports_batch_results_in_file_order(
    mixed_batch, tmp_path, capsys, caplog, graph_cli, make_completion,
):
    input_dir, load_classifier, load_dotenv, sdk = graph_cli
    for number in (3, 1, 2):
        (input_dir / f"{number}.txt").write_text(f"Document {number}.", encoding="utf-8")

    def respond(*, model, messages, **kwargs):
        prompt = messages[1]["content"]
        if model == "test-judge":
            assert json.loads(prompt)["source"] == "Document 1."
            content = '{"verdict":"PASS","issues":[]}'
        else:
            source = prompt.split("<user_input>\n", 1)[1].split("\n</user_input>", 1)[0]
            content = json.dumps({"summary": source, "key_points": ["first", "second", "third"],
                                  "helpful_response": "Ready."})
            if mixed_batch and source == "Document 2.":
                content = "invalid JSON"
        return make_completion(content, model=model)

    create = sdk.return_value.chat.completions.create
    create.side_effect = respond
    with caplog.at_level(logging.INFO):
        exit_code = main.main()

    assert exit_code == int(mixed_batch)
    output = capsys.readouterr().out
    results = json.loads(output)
    assert [row["status"] for row in results] == ["DONE", "PENDING" if mixed_batch else "DONE", "DONE"]
    assert [row["response"] and row["response"]["summary"] for row in results] == [
        "Document 1.", None if mixed_batch else "Document 2.", "Document 3.",
    ]
    assert all(set(row) == {"status", "message_for_user", "response"} for row in results)
    assert "stage=" not in output
    if mixed_batch:
        assert results[1]["message_for_user"] == "Ваш запрос в обработке"
        assert "invalid JSON" not in output + caplog.text
        assert "generator_format reason=json_invalid" in caplog.text
    assert "stop_reason=completed" in caplog.text
    assert ("stop_reason=error" in caplog.text) is mixed_batch
    load_classifier.assert_called_once_with()
    load_dotenv.assert_called_once_with(tmp_path / ".env")
    expected_models = ["test-generator", "test-judge"] + ["test-generator"] * (3 if mixed_batch else 2)
    assert [entry.kwargs["model"] for entry in create.call_args_list] == expected_models

    (report_file,) = (tmp_path / "experiments/local").iterdir()
    assert report_file.name.startswith("graph_")
    assert report_file.suffix == ".json"
    raw_report = report_file.read_text(encoding="utf-8")
    assert "dummy-cli-key" not in output + raw_report + caplog.text
    report = json.loads(raw_report)
    assert report["results"] == [row["response"] for row in results if row["status"] == "DONE"]
    assert report["examples_sha256"] == "214b2d9d835dbb0a1604955d5ca45506325aaade97f176a33436df0227e75582"
    assert report["judge"]["model"] == "test-judge"
    attempts = report["attempts"]
    assert [attempt["file"] for attempt in attempts] == ["1.txt", "2.txt", "3.txt"]
    assert len({attempt["run_id"] for attempt in attempts}) == 3
    assert [(attempt["calls"], attempt["judge_calls"]) for attempt in attempts] == [
        (1, 1), (2 if mixed_batch else 1, 0), (1, 0),
    ]
    assert [attempt["stop_reason"] for attempt in attempts] == [
        "completed", "error" if mixed_batch else "completed", "completed",
    ]
    assert attempts[0]["history"][-1]["metadata"]["verdict"] == "PASS"
    assert attempts[0]["prepared"]["classification"]["category"] == "meeting"
    if mixed_batch:
        failed = attempts[1]
        assert failed["history"][-1]["node"] == "revalidate"
        assert failed["raw_response"] == "invalid JSON"
        assert failed["result"] is None


def test_graph_cli_retries_both_roles_with_independent_limits(
    graph_cli, monkeypatch, make_completion, generator_payload, tmp_path, capsys, caplog, api_error, retry_sleep,
):
    input_dir, _, _, sdk = graph_cli
    (input_dir / "1.txt").write_text("Document 1.", encoding="utf-8")
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "75.5")
    monkeypatch.setenv("JUDGE_TIMEOUT_SECONDS", "30")
    create = sdk.return_value.chat.completions.create
    passed = make_completion('{"verdict":"PASS","issues":[]}')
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

    with caplog.at_level(logging.INFO):
        assert main.main() == 0

    output = capsys.readouterr().out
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
    assert "Private API error" not in output + caplog.text + raw_report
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
    checks = [s["metadata"] for s in document["history"] if s["node"].startswith("judge")]
    assert [(m["generation_number"], m["verdict"]) for m in checks] == [(1, "FAIL"), (2, "PASS")]
    assert all(json.loads(m["raw_response"])["verdict"] == m["verdict"] for m in checks)
    lines = [line for line in caplog.messages if f'run_id={document["run_id"]}' in line]
    calls = [dict(item.split("=", 1) for item in line.split()) for line in lines if "event=api_attempt" in line]
    assert len(calls) == 16
    assert [c["attempt"] for c in calls] == ["1", "2", "3", "4"] * 4
    assert [c.get("retry_delay_seconds") for c in calls] == ["1", "2", "4", None] * 4
    assert [c["status"] for c in calls] == ["error", "error", "error", "success"] * 4
    assert [c["generation_number"] for c in calls] == ["1"] * 8 + ["2"] * 8
    assert [c["role"] for c in calls] == (["generator"] * 4 + ["judge"] * 4) * 2
    assert calls[0]["status_code"] == "503" and calls[0]["reason"] == "APIStatusError"
    assert [calls[-1][key] for key in ("prompt_tokens", "completion_tokens", "reasoning_tokens")] == ["55", "8", "3"]
    assert all("prompt_tokens" not in item for item in calls[:-1])
    assert "judge_rejected" in caplog.text and "next_node=build_fallback" in caplog.text
    assert "route=low_nli" in caplog.text and "route=forced_judge" in caplog.text
    assert "status=succeeded" in lines[-1] and "public_status=DONE" in lines[-1]
    assert "generator_calls=8" in lines[-1] and "judge_calls=8" in lines[-1]
    assert all(value not in caplog.text for value in ("Document 1.", "Issue", "Corrected", "dummy-cli-key"))
    for node, calls, codes in [
        ("generate", 4, [503, 429, 502]), ("judge", 4, [504, 408, 500]),
        ("regenerate", 8, [503, 429, 502]), ("judge_retry", 8, [504, 408, 500]),
    ]:
        metadata = next(step["metadata"] for step in document["history"] if step["node"] == node)
        assert metadata["calls"] == calls
        attempts = metadata["api_attempts"]
        assert [item["status_code"] for item in attempts[:-1]] == codes
        assert [item["retry_delay_seconds"] for item in attempts[:-1]] == [1, 2, 4]
        success = {"attempt": 4, "status": "success"}
        if node == "judge_retry":
            success["usage"] = {"prompt_tokens": 55, "completion_tokens": 8, "reasoning_tokens": 3}
        assert attempts[-1] == success


@pytest.mark.parametrize("role", ["generator", "judge"])
@pytest.mark.parametrize("reason", ["empty_response", "no_choices", "truncated_response"])
def test_graph_cli_recognizes_incomplete_completions_for_both_roles(
    role, reason, graph_cli, make_completion, generator_payload, tmp_path, capsys, caplog,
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
    outcomes = [make_completion(json.dumps(generator_payload)), bad] if role == "judge" else [bad]
    create.side_effect = outcomes * 2

    assert main.main() == 1

    output = capsys.readouterr().out
    assert json.loads(output) == [
        {"status": "PENDING", "message_for_user": "Ваш запрос в обработке", "response": None},
    ]
    assert "Private partial response" not in output + caplog.text
    assert f"{role}_format reason={reason}" in caplog.text
    assert create.call_count == len(outcomes) * 2
    correction = create.call_args_list[len(outcomes)].kwargs["messages"][1]["content"]
    assert "Private partial response" not in correction
    assert ('"previous_response"' in correction) == (role == "judge")
    (report_file,) = (tmp_path / "experiments/local").iterdir()
    report = json.loads(report_file.read_text(encoding="utf-8"))
    assert report["results"] == []
    attempt, = report["attempts"]
    assert attempt["stop_reason"] == "error"
    assert attempt["status"] == "failed" and attempt["failure_reason"] == f"{role}_format"
    assert len(attempt["generations"]) == 2
    if role == "generator":
        assert all(item["raw_response"] is None for item in attempt["generations"])
    step = attempt["history"][-1]
    assert step["node"] == ("judge_retry" if role == "judge" else "regenerate")
    metadata = step["metadata"]
    assert metadata["error_kind"] == f"{role}_format"
    assert metadata["reason"] == reason
    assert metadata["calls"] == 2
    assert metadata["api_attempts"] == [{"attempt": 1, "status": "error", "reason": reason}]
    assert metadata["actual_model"] == f"test-{role}"
    assert "issues" not in metadata and "verdict" not in metadata


def test_graph_cli_logs_limits_without_echoing_model_data(
    graph_cli, make_completion, generator_payload, capsys, caplog,
):
    input_dir, _, _, sdk = graph_cli
    for name in ("1.txt", "2.txt"):
        (input_dir / name).write_text("Private document.", encoding="utf-8")
    too_long = make_completion(json.dumps(generator_payload | {"summary": "PrivateSummary " * 41}))
    extra = make_completion(json.dumps(generator_payload | {"PrivateKey": "PrivateValue"}))
    sdk.return_value.chat.completions.create.side_effect = [too_long, too_long, extra, extra]

    assert main.main() == 1

    output = capsys.readouterr().out
    assert "generator_format reason=word_limit field=summary limit=40 actual=41" in caplog.text
    assert "generator_format reason=extra_forbidden" in caplog.text
    assert "Private" not in output + caplog.text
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
    monkeypatch.setenv("PIPELINE_DEBUG", "true")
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


def test_classifier_load_failure_does_not_drop_documents(graph_cli, capsys, caplog, monkeypatch):
    input_dir, load_classifier, _, sdk = graph_cli
    monkeypatch.setenv("PIPELINE_DEBUG", "true")
    for number, text in enumerate(("First", "", "Last")):
        (input_dir / f"{number}.txt").write_text(text, encoding="utf-8")
    load_classifier.side_effect = OSError("private location")

    assert main.main() == 1
    output = capsys.readouterr().out
    pending = {
        "status": "PENDING", "message_for_user": "Ваш запрос в обработке [stage=setup, status=failed]",
        "response": None,
    }
    assert json.loads(output) == [
        pending, {"status": "VALIDATION_ERROR", "message_for_user": "Входной текст не должен быть пустым",
                  "response": None}, pending,
    ]
    assert "private location" not in output + caplog.text
    load_classifier.assert_called_once_with()
    sdk.assert_not_called()


def test_debug_batch_keeps_failed_candidates_and_issues_private(
    graph_cli, monkeypatch, capsys, caplog, tmp_path, make_completion,
):
    input_dir, load_classifier, _, sdk = graph_cli
    monkeypatch.setenv("PIPELINE_DEBUG", "true")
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
    ]

    assert main.main() == 1
    output = capsys.readouterr().out
    results = json.loads(output)
    assert [row["status"] for row in results] == ["VALIDATION_ERROR", "PENDING", "PENDING", "DONE"]
    assert [row["message_for_user"] for row in results] == [
        "Входной текст не должен быть пустым",
        "Ваш запрос в обработке [stage=judge_retry, status=failed]",
        "Ваш запрос в обработке [stage=read, status=failed]",
        "Ваш запрос успешно обработан [stage=END, status=succeeded]",
    ]
    assert all(row["response"] is None for row in results[:3])
    assert results[-1]["response"]["summary"] == "Accepted"
    for private in ("Hidden", "Rejected", "Private issue", "Document 1.", "UnicodeDecodeError", "dummy-cli-key"):
        assert private not in output
    assert "Private issue" not in caplog.text
    load_classifier.assert_called_once_with()
    assert load_classifier.return_value.classify.call_count == 2
    assert create.call_count == 5
    (report_file,) = (tmp_path / "experiments/local").iterdir()
    report = json.loads(report_file.read_text(encoding="utf-8"))
    assert report["results"] == [results[-1]["response"]]
    blank, rejected, unreadable, accepted = report["attempts"]
    for attempt in (blank, unreadable):
        assert "run_id" not in attempt
        assert attempt["calls"] == attempt["judge_calls"] == 0
    assert rejected["result"] is None
    assert rejected["failure_reason"] == "judge_rejected" and rejected["last_node"] == "judge_retry"
    assert rejected["history"][-1]["metadata"]["issues"] == ["Private issue"]
    assert accepted["stop_reason"] == "completed"


@pytest.mark.parametrize("failure", [401, 503, "execution"])
def test_failed_run_logs_safe_reason_without_recording(
    failure, graph_cli, api_error, monkeypatch, capsys, caplog, tmp_path,
):
    input_dir, _, _, sdk = graph_cli
    monkeypatch.setattr(sys, "argv", ["main.py", "--graph", str(input_dir)])
    monkeypatch.setenv("PIPELINE_DEBUG", "true")
    (input_dir / "1.txt").write_text("Private input", encoding="utf-8")
    error = ValueError("Private dummy-cli-key") if failure == "execution" else api_error(failure)
    sdk.return_value.chat.completions.create.side_effect = error
    with caplog.at_level(logging.INFO):
        assert main.main() == 1
    output = capsys.readouterr().out
    assert not (tmp_path / "experiments").exists()
    assert "Private" not in output + caplog.text and "dummy-cli-key" not in output + caplog.text
    assert json.loads(output)[0]["response"] is None
    assert "stage=generate, status=failed" in output
    end = caplog.messages[-1]
    assert "status=failed" in end and "public_status=PENDING" in end and "last_node=generate" in end
    reason = "execution_error" if failure == "execution" else "generator_call"
    assert f"failure_reason={reason}" in end
    assert f"generator_calls={4 if failure == 503 else 1}" in end


def test_graph_report_failure_does_not_log_exception_text(graph_cli, monkeypatch, caplog, make_completion):
    input_dir, _, _, sdk = graph_cli
    (input_dir / "1.txt").write_text("Document", encoding="utf-8")
    sdk.return_value.chat.completions.create.return_value = make_completion("invalid")
    monkeypatch.setattr(main, "_write_report", Mock(side_effect=OSError("Private dummy-cli-key")))
    assert main.main() == 1
    assert "OSError" in caplog.text and "Private" not in caplog.text


def test_sdk_debug_and_api_error_cannot_expose_request_or_key(graph_cli, monkeypatch, caplog, capsys, tmp_path):
    input_dir, _, _, _ = graph_cli
    (input_dir / "1.txt").write_text("Private document", encoding="utf-8")
    monkeypatch.setenv("PIPELINE_DEBUG", "true")

    def reject(request):
        assert request.headers["authorization"] == "Bearer dummy-cli-key"
        return httpx.Response(401, json={"error": {"message": "Private error using dummy-cli-key"}})

    with httpx.Client(transport=httpx.MockTransport(reject)) as client:
        monkeypatch.setattr("llm_client.OpenAI", partial(OpenAI, http_client=client))
        with caplog.at_level(logging.DEBUG), caplog.at_level(logging.DEBUG, logger="openai"):
            assert main.main() == 1
            assert logging.getLogger("openai").level == logging.DEBUG
    output = capsys.readouterr().out
    assert "Private" not in output + caplog.text
    assert "status_code=401" in caplog.text
    report, = (tmp_path / "experiments/local").iterdir()
    assert "dummy-cli-key" not in output + caplog.text + report.read_text(encoding="utf-8")
