import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from unittest.mock import Mock, call

import pytest
from httpx import Request
from openai import APITimeoutError

from graph import END
from pipeline import build_pipeline
from run_store import RunStore
from state import PipelineState, RunContext


BASE_PATH = ["extract", "classify", "build", "generate", "validate", "self_check"]


def test_full_document_path_skips_judge_at_threshold(
    labels, source_text, generator_payload, make_classifier, make_client, graph_threshold,
):
    generator = make_client(json.dumps(generator_payload))
    generator_factory = Mock(return_value=generator)
    judge_factory = Mock()
    classifier = make_classifier(scores=[0.8, 0.9, graph_threshold, 0.7])
    graph = build_pipeline(classifier, generator_factory, judge_client_factory=judge_factory)

    store = RunStore()
    state = graph.run(PipelineState(source_text), on_update=store.save)

    assert state.stop_reason == "completed"
    snapshot = store.get(state.context.run_id, state.context.user_id)
    assert snapshot.to_response().model_dump() == {
        "status": "DONE", "message_for_user": "Ваш запрос успешно обработан", "response": state.result.model_dump(),
    }
    assert snapshot.to_response(debug=True).message_for_user == (
        "Ваш запрос успешно обработан [stage=END, status=succeeded]"
    )
    assert [step.node for step in state.history] == BASE_PATH
    assert state.history[-1].next_node == END
    assert state.history[-1].metadata["min_entailment"] == graph_threshold
    assert state.result.model_dump() == {
        "summary": generator_payload["summary"],
        "key_points": generator_payload["key_points"],
        "final_answer": generator_payload["helpful_response"],
        "category": labels.category,
        "sentiment": labels.sentiment,
    }
    classifier.classify.assert_called_once_with(source_text)
    assert classifier.entailment.call_args_list == [
        call(source_text, field) for field in (generator_payload["summary"], *generator_payload["key_points"])
    ]
    generator_factory.assert_called_once_with()
    generator.complete.assert_called_once_with(
        state.prepared_prompt.system_prompt, state.prepared_prompt.user_prompt,
    )
    judge_factory.assert_not_called()
    assert (state.generation_calls, state.judge_calls) == (1, 0)


@pytest.mark.parametrize(
    ("outcome", "stop_reason", "status", "verdict", "error_kind"),
    [
        pytest.param('{"verdict":"PASS","issues":[]}', "completed", "succeeded", "PASS", None, id="judge-pass"),
        pytest.param('{"verdict":"FAIL","issues":["Unclear facts"]}', "error", "failed", "FAIL", "judge_rejected",
                     id="judge-rejected"),
        pytest.param("invalid JSON", "error", "failed", None, "judge_format", id="bad-judge-json-keeps-candidate"),
        pytest.param(APITimeoutError(request=Request("POST", "http://localhost:11434/v1")),
                     "error", "failed", None, "judge_call", id="judge-timeout"),
    ],
)
def test_judge_path_publishes_only_accepted_candidate(
    outcome, stop_reason, status, verdict, error_kind, source_text, generator_payload, make_classifier,
    make_client, graph_threshold,
):
    classifier = make_classifier(scores=[0.9, 0.4, 0.9, 0.9])
    generator = make_client(json.dumps(generator_payload))
    judge = make_client(outcome)
    graph = build_pipeline(classifier, lambda: generator, judge_client_factory=lambda: judge)
    store = RunStore()

    state = graph.run(PipelineState(source_text), on_update=store.save)

    assert [step.node for step in state.history] == [*BASE_PATH, "judge"]
    assert state.history[-2].next_node == "judge"
    assert state.stop_reason == stop_reason
    assert (state.generation_calls, state.judge_calls) == (1, 1)
    assert generator.complete.call_count == judge.complete.call_count == 1
    step = state.history[-1]
    snapshot = store.get(state.context.run_id, state.context.user_id)
    assert snapshot.status == status
    assert snapshot.stop_reason == stop_reason
    assert snapshot.result == state.result
    assert snapshot.result.final_answer == generator_payload["helpful_response"]
    if verdict:
        assert state.self_check.verdict == verdict
        assert step.metadata["verdict"] == verdict
    else:
        assert state.self_check is None
    if error_kind:
        assert step.metadata["error_kind"] == error_kind
        assert step.next_node is None
        assert snapshot.current_node == "judge"
        assert snapshot.error == step.error
        expected_error = {
            "judge_rejected": "Judge отклонил ответ", "judge_format": "невалидный JSON", "judge_call": "APITimeoutError",
        }
        assert expected_error[error_kind] in snapshot.error
        assert snapshot.to_response().model_dump() == {
            "status": "PENDING", "message_for_user": "Ваш запрос в обработке", "response": None,
        }
        assert snapshot.to_response(debug=True).model_dump() == {
            "status": "PENDING", "message_for_user": "Ваш запрос в обработке [stage=judge, status=failed]",
            "response": None,
        }
    else:
        assert snapshot.to_response().status == "DONE"
        assert snapshot.to_response().response == state.result
        assert step.next_node == END
        assert snapshot.current_node is None
        assert snapshot.error is None


@pytest.mark.parametrize(("failure", "failed_node", "message"), [
    ("invalid_json", "validate", "невалидный JSON"),
    ("missing_field", "validate", "helpful_response"),
    ("timeout", "generate", "APITimeoutError"),
])
def test_generator_failure_ends_the_run_after_one_call(
    failure, failed_node, message, source_text, generator_payload, make_classifier, make_client, graph_threshold,
):
    if failure == "timeout":
        response = APITimeoutError(request=Request("POST", "http://localhost:11434/v1"))
    elif failure == "missing_field":
        del generator_payload["helpful_response"]
        response = json.dumps(generator_payload)
    else:
        response = "Текст вместо JSON"
    generator = make_client(response)
    judge_factory = Mock()
    classifier = make_classifier()
    graph = build_pipeline(classifier, lambda: generator, judge_client_factory=judge_factory)
    store = RunStore()

    state = graph.run(PipelineState(source_text), on_update=store.save)

    assert state.stop_reason == "error"
    assert state.result is None
    assert (state.generation_calls, state.judge_calls) == (1, 0)
    generator.complete.assert_called_once()
    classifier.entailment.assert_not_called()
    judge_factory.assert_not_called()
    step = state.history[-1]
    assert step.node == failed_node
    assert step.next_node is None
    assert state.history[3].metadata["calls"] == 1
    assert message in step.error
    snapshot = store.get(state.context.run_id, state.context.user_id)
    assert (snapshot.status, snapshot.current_node, snapshot.result) == ("failed", failed_node, None)


def test_current_generation_accepts_summary_over_word_limit(
    source_text, generator_payload, make_classifier, make_client, graph_threshold,
):
    generator_payload["summary"] = " ".join(["слово"] * 41)
    generator = make_client(json.dumps(generator_payload))
    graph = build_pipeline(make_classifier(), lambda: generator)

    state = graph.run(PipelineState(source_text))

    assert state.stop_reason == "completed"
    assert state.result.summary == generator_payload["summary"]


def test_blank_document_stops_at_extract_before_model_calls(make_classifier, graph_threshold):
    classifier = make_classifier()
    factory = Mock()
    graph = build_pipeline(classifier, factory)

    state = graph.run(PipelineState(" \n\t "))

    assert state.stop_reason == "error"
    (step,) = state.history
    assert step.node == "extract"
    assert "EmptyInputError" in step.error
    classifier.classify.assert_not_called()
    factory.assert_not_called()


def test_parallel_runs_keep_results_and_failures_separate(make_classifier, make_client, graph_threshold):
    texts = ("Document one.", "Document two.", "Document three.")
    barrier = Barrier(len(texts), timeout=5)
    classifier = make_classifier()
    classifier.entailment.side_effect = lambda source, claim: 0.4 if source == texts[2] else 0.9

    def respond(system, user):
        source = user.split("<user_input>\n", 1)[1].split("\n</user_input>", 1)[0]
        barrier.wait()
        if source == texts[1]:
            return "invalid JSON"
        return json.dumps({"summary": source, "key_points": ["one", "two", "three"], "helpful_response": source})

    def create_generator():
        client = make_client()
        client.complete.side_effect = respond
        return client

    judge = make_client('{"verdict":"PASS","issues":[]}')
    graph = build_pipeline(classifier, create_generator, judge_client_factory=lambda: judge)
    store = RunStore()

    def run(item):
        index, source = item
        state = PipelineState(source, context=RunContext(user_id=f"user-{index}"))
        return graph.run(state, on_update=store.save)

    with ThreadPoolExecutor(max_workers=len(texts)) as pool:
        states = list(pool.map(run, enumerate(texts)))

    assert len({state.context.run_id for state in states}) == len(texts)
    assert [state.stop_reason for state in states] == ["completed", "error", "completed"]
    assert [(state.generation_calls, state.judge_calls) for state in states] == [(1, 0), (1, 0), (1, 1)]
    assert [state.result.final_answer if state.result else None for state in states] == [texts[0], None, texts[2]]
    assert [[step.node for step in state.history] for state in states] == [
        BASE_PATH, BASE_PATH[:-1], [*BASE_PATH, "judge"],
    ]
    for index, (state, status) in enumerate(zip(states, ["succeeded", "failed", "succeeded"], strict=True)):
        run_id = state.context.run_id
        snapshot = store.get(run_id, user_id=f"user-{index}")
        assert snapshot.status == status
        assert snapshot.to_response().status == ("PENDING" if index == 1 else "DONE")
        assert snapshot.to_response().response == state.result
        assert snapshot.result == state.result
        assert snapshot.history == tuple(state.history)
        assert store.get(run_id, user_id=f"user-{(index + 1) % len(states)}") is None
    judge.complete.assert_called_once()
    assert json.loads(judge.complete.call_args.args[1])["source"] == texts[2]
