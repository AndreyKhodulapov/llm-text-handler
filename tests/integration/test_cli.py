import json
import logging
import os
import sys
from unittest.mock import Mock

import pytest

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
    assert "stop_reason=completed" in caplog.text
    assert ("stop_reason=error" in caplog.text) is mixed_batch
    load_classifier.assert_called_once_with()
    load_dotenv.assert_called_once_with(tmp_path / ".env")
    assert [entry.kwargs["model"] for entry in create.call_args_list] == [
        "test-generator", "test-judge", "test-generator", "test-generator",
    ]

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
    assert [(attempt["calls"], attempt["judge_calls"]) for attempt in attempts] == [(1, 1), (1, 0), (1, 0)]
    assert [attempt["stop_reason"] for attempt in attempts] == [
        "completed", "error" if mixed_batch else "completed", "completed",
    ]
    assert attempts[0]["history"][-1]["metadata"]["verdict"] == "PASS"
    assert attempts[0]["prepared"]["classification"]["category"] == "meeting"
    if mixed_batch:
        failed = attempts[1]
        assert failed["history"][-1]["node"] == "validate"
        assert failed["raw_response"] == "invalid JSON"
        assert failed["result"] is None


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
        make_completion('{"summary":"Accepted","key_points":["a","b","c"],"helpful_response":"Ready"}'),
    ]

    assert main.main() == 1
    output = capsys.readouterr().out
    results = json.loads(output)
    assert [row["status"] for row in results] == ["VALIDATION_ERROR", "PENDING", "PENDING", "DONE"]
    assert [row["message_for_user"] for row in results] == [
        "Входной текст не должен быть пустым",
        "Ваш запрос в обработке [stage=judge, status=failed]",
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
    assert create.call_count == 3
    (report_file,) = (tmp_path / "experiments/local").iterdir()
    report = json.loads(report_file.read_text(encoding="utf-8"))
    assert report["results"] == [results[-1]["response"]]
    blank, rejected, unreadable, accepted = report["attempts"]
    for attempt in (blank, unreadable):
        assert "run_id" not in attempt
        assert attempt["calls"] == attempt["judge_calls"] == 0
    assert rejected["result"]["summary"] == "Hidden"
    assert rejected["history"][-1]["metadata"]["issues"] == ["Private issue"]
    assert accepted["stop_reason"] == "completed"
