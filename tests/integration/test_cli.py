import json
import logging
import os
import sys
from unittest.mock import Mock

import pytest

import main


@pytest.mark.parametrize("mixed_batch", [False, True], ids=["successful-batch", "mixed-batch"])
def test_graph_cli_reports_batch_results_in_file_order(
    mixed_batch, tmp_path, capsys, caplog, monkeypatch, make_classifier, make_completion, graph_threshold,
):
    input_dir = tmp_path / "documents"
    input_dir.mkdir()
    for number in (3, 1, 2):
        (input_dir / f"{number}.txt").write_text(f"Document {number}.", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["main.py", "--graph", "--record", "local", str(input_dir)])
    monkeypatch.setattr(main, "PROJECT_DIR", tmp_path)
    load_dotenv = Mock()
    monkeypatch.setattr(main, "load_dotenv", load_dotenv)
    for name in tuple(os.environ):
        if name.startswith(("LLM_", "JUDGE_")):
            monkeypatch.delenv(name)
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
    assert [row["summary"] for row in results] == (
        ["Document 1.", "Document 3."] if mixed_batch else ["Document 1.", "Document 2.", "Document 3."]
    )
    assert all("stop_reason" not in row for row in results)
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
    assert report["results"] == results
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
