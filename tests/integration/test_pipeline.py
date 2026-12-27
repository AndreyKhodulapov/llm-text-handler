import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from unittest.mock import Mock, call

import pytest
from httpx import Request
from openai import APITimeoutError

from app.core.errors import ModelResponseError
from app.core.pipeline_logging import graph_logging
from app.graph.executor import execute_graph
from app.graph.graph import END
from app.graph.pipeline import build_pipeline
from app.graph.state import PipelineState, RunContext
from app.repositories.run_repository import RunRepository


BASE_PATH = ["extract", "classify", "build", "generate", "validate", "self_check"]
RETRY_PATH = ["build_fallback", "regenerate", "revalidate", "self_check_retry"]
PASS = '{"verdict":"PASS","issues":[]}'
FAIL = '{"verdict":"FAIL","issues":["Unclear facts"]}'
DUPLICATE = r'{"verdict":"FAIL","issues":["Private"],"ver\u0064ict":"PASS","issues":[]}'


def test_full_document_path_publishes_only_judged_result(
    labels, source_text, generator_payload, make_classifier, make_client,
):
    generator = make_client(json.dumps(generator_payload))
    generator_factory = Mock(return_value=generator)
    judge = make_client(PASS)
    judge_factory = Mock(return_value=judge)
    classifier = make_classifier()
    graph = build_pipeline(classifier, generator_factory, judge_client_factory=judge_factory)

    store = RunRepository()
    state = graph.run(PipelineState(source_text), on_update=store.save)

    assert state.stop_reason == "completed"
    snapshot = store.get(state.context.run_id, state.context.user_id)
    assert snapshot.to_response().model_dump() == {
        "status": "DONE", "message_for_user": "Ваш запрос успешно обработан", "response": state.result.model_dump(),
    }
    assert [step.node for step in state.history] == BASE_PATH
    assert state.history[-1].next_node == END
    assert state.history[-1].metadata["verdict"] == "PASS"
    assert state.result.model_dump() == {
        "summary": generator_payload["summary"],
        "key_points": generator_payload["key_points"],
        "final_answer": generator_payload["helpful_response"],
        "category": labels.category,
        "sentiment": labels.sentiment,
    }
    classifier.extract_features.assert_called_once_with(source_text)
    generator_factory.assert_called_once_with()
    generator.complete.assert_called_once_with(
        state.prepared_prompt.system_prompt, state.prepared_prompt.user_prompt,
    )
    judge_factory.assert_called_once_with()
    assert json.loads(judge.complete.call_args.args[1]) == {"source": source_text, "result": state.result.model_dump()}
    assert (state.generation_calls, state.judge_calls) == (1, 1)


def test_long_document_routes_full_source_to_judge(generator_payload, make_classifier, make_client):
    source = "Текст документа. " * 512 + "Важное уточнение в конце."
    classifier = make_classifier()
    generator = make_client(json.dumps(generator_payload))
    judge = make_client(PASS)
    graph = build_pipeline(classifier, lambda: generator, judge_client_factory=lambda: judge)

    state = graph.run(PipelineState(source))

    assert [step.node for step in state.history] == BASE_PATH
    assert state.self_check.verdict == "PASS"
    assert json.loads(judge.complete.call_args.args[1])["source"] == source
    assert state.result is not None


def test_first_judge_pass_publishes_candidate_only_at_end(
    source_text, generator_payload, make_classifier, make_client,
):
    classifier = make_classifier()
    generator = make_client(json.dumps(generator_payload))
    judge = make_client(PASS)
    graph = build_pipeline(classifier, lambda: generator, judge_client_factory=lambda: judge)
    store = RunRepository()
    snapshots = []

    def save(state, node):
        store.save(state, node)
        snapshots.append(store.get(state.context.run_id, state.context.user_id))

    state = graph.run(PipelineState(source_text), on_update=save)

    assert [step.node for step in state.history] == BASE_PATH
    assert state.history[-1].next_node == END
    assert (state.generation_calls, state.judge_calls) == (1, 1)
    assert state.generation_number == 1
    assert state.self_check.verdict == "PASS"
    assert all(snapshot.status == "running" and snapshot.result is None for snapshot in snapshots[:-1])
    assert all(snapshot.to_response().response is None for snapshot in snapshots[:-1])
    assert snapshots[-1].status == "succeeded"
    assert snapshots[-1].to_response().response == state.result
    assert state.result.final_answer == generator_payload["helpful_response"]


@pytest.mark.parametrize(("initial", "corrected"), [
    ([FAIL], [PASS]),
    ([FAIL], [FAIL]),
    ([FAIL], ["invalid JSON", PASS]),
    ([FAIL], [DUPLICATE, DUPLICATE]),
    (["invalid JSON", PASS], []),
    (["invalid JSON", FAIL], [PASS]),
    (["invalid JSON", "invalid JSON"], []),
    (["invalid JSON", DUPLICATE], []),
    ([DUPLICATE, PASS], []),
    ([DUPLICATE, FAIL], ["invalid JSON", PASS]),
    ([DUPLICATE, FAIL], [DUPLICATE, "invalid JSON"]),
    ([DUPLICATE, DUPLICATE], []),
])
def test_judge_retries_format_per_candidate_and_corrects_only_after_fail(
    initial, corrected, source_text, generator_payload, make_classifier, make_client,
):
    classifier = make_classifier()
    original = json.dumps(generator_payload)
    updated = generator_payload | {"summary": "Corrected summary", "helpful_response": "Corrected answer"}
    generator = make_client(original, json.dumps(updated))
    judge = make_client(*initial, *corrected)
    graph = build_pipeline(classifier, lambda: generator, judge_client_factory=lambda: judge)
    store = RunRepository()

    state = graph.run(PipelineState(source_text), on_update=store.save)

    snapshot = store.get(state.context.run_id, state.context.user_id)
    path = [*BASE_PATH, "route_recovery"]
    if len(initial) == 2:
        path.append("judge_format_retry")
    if corrected:
        path.extend(RETRY_PATH)
        if len(corrected) == 2:
            path.append("judge_corrected_format_retry")
    assert [step.node for step in snapshot.history] == path
    generations = 2 if corrected else 1
    assert state.generation_number == state.generation_calls == generations
    assert state.judge_calls == len(initial) + len(corrected)
    classifier.extract_features.assert_called_once_with(source_text)
    assert state.generations is None
    checks = [step for step in snapshot.history if step.metadata.get("role") == "judge"]
    calls = judge.complete.call_args_list
    for index, (step, response) in enumerate(zip(checks, initial + corrected, strict=True)):
        attempt = index + 1 if index < len(initial) else index - len(initial) + 1
        assert step.metadata["generation_number"] == (1 if index < len(initial) else 2)
        assert step.metadata["judge_attempt"] == attempt
        system, payload = calls[index].args
        expected = generator_payload if index < len(initial) else updated
        candidate = json.loads(payload)["result"]
        assert candidate["summary"] == expected["summary"]
        assert candidate["final_answer"] == expected["helpful_response"]
        if attempt == 2:
            assert payload == calls[index - 1].args[1]
            assert system != calls[index - 1].args[0] and "Private" not in system
        if response not in (PASS, FAIL):
            assert step.metadata["error_kind"] == "judge_format"
            assert step.metadata["reason"] == ("duplicate_key" if response == DUPLICATE else "json_invalid")
            assert "issues" not in step.metadata and "verdict" not in step.metadata

    if corrected:
        assert checks[len(initial) - 1].metadata["error_kind"] == "judge_rejected"
        initial_prompt, fallback_prompt = [entry.args[1] for entry in generator.complete.call_args_list]
        feedback = json.loads(fallback_prompt.removeprefix(initial_prompt))
        assert feedback["previous_response"] == original
        assert feedback["issues"] == ["Unclear facts"]
        assert "Private" not in fallback_prompt
    else:
        assert state.correction_feedback is None and state.raw_response == original

    last = snapshot.history[-1]
    verdict = (corrected or initial)[-1]
    if verdict == PASS:
        assert last.next_node == END
        assert snapshot.stop_reason == "completed" and snapshot.failure_reason is None
        assert snapshot.to_response().status == "DONE"
        assert snapshot.result.summary == ("Corrected summary" if corrected else generator_payload["summary"])
        assert state.self_check.verdict == "PASS"
        assert last.metadata["verdict"] == "PASS"
        assert json.loads(calls[-1].args[1])["result"] == snapshot.to_response().response.model_dump()
    else:
        assert last.next_node is None
        assert snapshot.status == "failed" and snapshot.stop_reason == "error"
        assert snapshot.error == last.error and snapshot.current_node == path[-1]
        assert snapshot.result is state.result is None
        assert snapshot.to_response().model_dump() == {
            "status": "FAILED", "message_for_user": "Не удалось обработать документ", "response": None,
        }
        if verdict == FAIL:
            assert snapshot.failure_reason == "judge_rejected"
            assert state.self_check.verdict == "FAIL"
        else:
            assert state.self_check is None
            assert snapshot.failure_reason == "judge_format"


@pytest.mark.parametrize("defect", [
    "empty_response", "no_choices", "truncated_response", "json_invalid",
    "missing", "extra_forbidden", "string_type", "word_limit", "duplicate_key",
])
def test_corrected_generation_requires_pass_on_corrected_result(
    defect, source_text, generator_payload, make_classifier, make_client,
):
    invalid = {
        "json_invalid": "bad JSON",
        "duplicate_key": '{"PrivateKey":"PrivateValue","PrivateKey":null}',
        "missing": "{}",
        "extra_forbidden": json.dumps(generator_payload | {"extra": True}),
        "string_type": json.dumps(generator_payload | {"summary": 0}),
        "word_limit": json.dumps(generator_payload | {"summary": "word " * 41}),
    }
    bad = invalid.get(defect, ModelResponseError(defect, "Private details"))
    fixed = {"summary": generator_payload["summary"]} if defect == "word_limit" else generator_payload
    generator = make_client(bad, json.dumps(fixed))
    judge = make_client(PASS)
    judge_factory = Mock(return_value=judge)
    classifier = make_classifier()
    graph = build_pipeline(classifier, lambda: generator, judge_client_factory=judge_factory)
    store = RunRepository()

    state = graph.run(PipelineState(source_text), on_update=store.save)

    first_path = BASE_PATH[:-1] if defect in invalid else BASE_PATH[:-2]
    snapshot = store.get(state.context.run_id, state.context.user_id)
    assert [step.node for step in snapshot.history] == [*first_path, *RETRY_PATH]
    failed = snapshot.history[len(first_path) - 1]
    assert failed.next_node == "build_fallback" and failed.error is None
    assert failed.metadata["reason"] == defect
    assert snapshot.history[-1].next_node == END
    assert snapshot.stop_reason == "completed"
    public = snapshot.to_response()
    assert public.status == "DONE" and public.response == state.result
    assert public.response.summary == generator_payload["summary"]
    assert (state.generation_calls, state.judge_calls) == (2, 1)
    classifier.extract_features.assert_called_once_with(source_text)
    judge_factory.assert_called_once_with()
    assert snapshot.history[-1].metadata["generation_number"] == 2
    assert snapshot.history[-1].metadata["verdict"] == "PASS"
    assert json.loads(judge.complete.call_args.args[1]) == {"source": source_text, "result": public.response.model_dump()}
    initial, correction = [entry.args[1] for entry in generator.complete.call_args_list]
    if defect == "word_limit":
        assert json.loads(correction) == {
            "source": source_text, "fields": {"summary": {"actual": 41, "limit": 40}},
        }
        return
    assert correction.startswith(initial)
    data = json.loads(correction.removeprefix(initial))
    if defect == "duplicate_key":
        assert "ровно один раз" in data["reason"]
        assert "Private" not in correction and "previous_response" not in data
    else:
        assert data.get("previous_response") == invalid.get(defect)
    assert "Private details" not in correction


@pytest.mark.parametrize("verdict", [PASS, FAIL])
def test_generator_correction_spends_only_correction_before_self_check(
    verdict, source_text, generator_payload, make_classifier, make_client,
):
    classifier = make_classifier()
    generator = make_client("{}", json.dumps(generator_payload))
    judge = make_client(verdict)
    graph = build_pipeline(classifier, lambda: generator, judge_client_factory=lambda: judge)
    store = RunRepository()

    state = graph.run(PipelineState(source_text), on_update=store.save)

    assert [step.node for step in state.history] == [*BASE_PATH[:-1], *RETRY_PATH]
    assert (state.generation_calls, state.judge_calls) == (2, 1)
    snapshot = store.get(state.context.run_id, state.context.user_id)
    if verdict == FAIL:
        assert snapshot.stop_reason == "error" and snapshot.status == "failed"
        assert snapshot.current_node == "self_check_retry"
        assert snapshot.to_response().status == "FAILED"
        assert snapshot.to_response().response is None
        assert snapshot.result is None
    else:
        assert snapshot.stop_reason == "completed"
        assert snapshot.to_response().status == "DONE"
        assert snapshot.result.summary == generator_payload["summary"]


@pytest.mark.parametrize(("failure", "message", "reason"), [
    ("invalid_json", "невалидный JSON", "json_invalid"),
    ("duplicate_key", "повторяется", "duplicate_key"),
    ("missing_field", "helpful_response", "missing"),
    ("word_limit", "summary: допустимо не более 40 слов, получено 41", "word_limit"),
])
def test_repeated_invalid_generation_stops_at_revalidate(
    failure, message, reason, source_text, generator_payload, make_classifier, make_client,
):
    if failure == "missing_field":
        del generator_payload["helpful_response"]
        response = json.dumps(generator_payload)
    elif failure == "duplicate_key":
        response = '{"summary":"Private",' + json.dumps(generator_payload)[1:]
    elif failure == "word_limit":
        response = json.dumps(generator_payload | {"summary": "слово " * 41})
    else:
        response = "Текст вместо JSON"
    retry = json.dumps({"summary": "слово " * 41}) if failure == "word_limit" else response
    generator = make_client(response, retry)
    judge_factory = Mock()
    classifier = make_classifier()
    graph = build_pipeline(classifier, lambda: generator, judge_client_factory=judge_factory)
    store = RunRepository()

    state = graph.run(PipelineState(source_text), on_update=store.save)

    assert state.stop_reason == "error"
    assert state.result is None
    assert (state.generation_calls, state.judge_calls) == (2, 0)
    assert generator.complete.call_count == 2
    judge_factory.assert_not_called()
    step = state.history[-1]
    assert step.node == "revalidate"
    assert step.next_node is None
    assert state.history[3].metadata["calls"] == 1
    assert message in step.error
    assert step.metadata["reason"] == reason
    assert step.metadata["error_kind"] == "generator_format"
    assert "retryable" not in step.metadata
    if failure == "word_limit":
        assert step.metadata == {
            "generation_number": 2,
            "error_kind": "generator_format", "reason": "word_limit", "field": "summary", "limit": 40, "actual": 41,
            "violations": [{"field": "summary", "limit": 40, "actual": 41}],
        }
    snapshot = store.get(state.context.run_id, state.context.user_id)
    assert (snapshot.status, snapshot.current_node, snapshot.result) == ("failed", "revalidate", None)
    assert snapshot.to_response().status == "FAILED"
    assert snapshot.to_response().response is None


@pytest.mark.parametrize("node", ["generate", "self_check"])
@pytest.mark.parametrize("failures", range(4))
def test_transient_failure_recovers_in_same_node(
    node, failures, source_text, generator_payload, make_classifier, make_client,
    api_error, retry_sleep,
):
    errors = [api_error(503) for _ in range(failures)]
    generator = make_client(*(errors if node == "generate" else []), json.dumps(generator_payload))
    judge = make_client(*(errors if node == "self_check" else []), PASS)
    generate_factory = Mock(return_value=generator)
    judge_factory = Mock(return_value=judge)
    classifier = make_classifier()
    graph = build_pipeline(classifier, generate_factory, judge_client_factory=judge_factory)
    store = RunRepository()

    state = graph.run(PipelineState(source_text), on_update=store.save)

    snapshot = store.get(state.context.run_id, state.context.user_id)
    assert snapshot.to_response().status == "DONE"
    assert [step.node for step in snapshot.history] == BASE_PATH
    classifier.extract_features.assert_called_once_with(source_text)
    generate_factory.assert_called_once_with()
    judge_factory.assert_called_once_with()
    calls = failures + 1
    assert (state.generation_calls, state.judge_calls) == ((calls, 1) if node == "generate" else (1, calls))
    client = generator if node == "generate" else judge
    assert client.complete.call_args_list == [client.complete.call_args] * calls
    assert retry_sleep.call_args_list == [call(1), call(2), call(4)][:failures]
    metadata = next(step.metadata for step in snapshot.history if step.node == node)
    assert metadata["calls"] == calls
    assert not {"reason", "error_kind", "retryable", "status_code"} & metadata.keys()
    attempts = metadata["api_attempts"]
    assert [entry["attempt"] for entry in attempts] == list(range(1, calls + 1))
    assert [entry["retry_delay_seconds"] for entry in attempts[:-1]] == [1, 2, 4][:failures]
    assert attempts[-1] == {"attempt": calls, "status": "success", "usage": client.usage}


@pytest.mark.parametrize("node", ["generate", "self_check", "regenerate", "self_check_retry"])
@pytest.mark.parametrize("status", [401, 503, "timeout"])
def test_api_failure_records_final_error_and_stops_at_failed_node(
    node, status, source_text, generator_payload, make_classifier, make_client,
    api_error, retry_sleep,
):
    calls = 1 if status == 401 else 4
    errors = [
        APITimeoutError(request=Request("POST", "http://localhost")) if status == "timeout" else api_error(status)
        for _ in range(calls)
    ]
    on_retry = node in ("regenerate", "self_check_retry")
    at_judge = node in ("self_check", "self_check_retry")
    valid = json.dumps(generator_payload)
    generators = [valid] if on_retry else []
    judgments = [FAIL] if on_retry else []
    generator = make_client(*generators, *([valid] if at_judge else errors))
    judge = make_client(*judgments, *errors)
    classifier = make_classifier()
    graph = build_pipeline(classifier, lambda: generator, judge_client_factory=lambda: judge)
    store = RunRepository()

    state = graph.run(PipelineState(source_text), on_update=store.save)

    step = state.history[-1]
    assert step.node == node
    assert step.metadata["error_kind"] == ("judge_call" if at_judge else "generator_call")
    assert step.metadata["retryable"] is (status != 401)
    assert step.metadata.get("status_code") == (None if status == "timeout" else status)
    assert step.metadata["reason"] == type(errors[-1]).__name__
    assert len(step.metadata["api_attempts"]) == calls
    assert step.metadata["calls"] == calls + int(on_retry)
    assert all(entry["status"] == "error" for entry in step.metadata["api_attempts"])
    assert "retry_delay_seconds" not in step.metadata["api_attempts"][-1]
    assert retry_sleep.call_args_list == [call(1), call(2), call(4)][:calls - 1]
    assert state.stop_reason == "error"
    assert state.generation_calls == len(generators) + (1 if at_judge else calls)
    assert state.judge_calls == len(judgments) + (calls if at_judge else 0)
    assert state.result is None
    if node == "regenerate":
        assert state.candidate is state.raw_response is state.self_check is None
    assert (generator.complete.call_count, judge.complete.call_count) == (state.generation_calls, state.judge_calls)
    snapshot = store.get(state.context.run_id, state.context.user_id)
    assert snapshot.status == "failed"
    assert snapshot.current_node == node
    assert snapshot.error == step.error
    assert snapshot.to_response().status == "FAILED"
    assert snapshot.to_response().response is None


@pytest.mark.parametrize("node", ["validate", "self_check"])
def test_english_instructions_do_not_trigger_russian_correction(
    node, source_text, generator_payload, make_classifier, make_client,
):
    generator = make_client("{}" if node == "validate" else json.dumps(generator_payload))
    judge = make_client(FAIL)
    graph = build_pipeline(
        make_classifier(), lambda: generator,
        instruction_language="en", judge_client_factory=lambda: judge,
    )

    state = graph.run(PipelineState(source_text))

    assert state.stop_reason == "error"
    assert state.history[-1].node == node
    assert state.generation_calls == 1
    assert state.result is None


@pytest.mark.parametrize("failure_node", ["revalidate", "self_check_retry"])
def test_invalid_correction_after_judge_rejection_never_reuses_first_candidate(
    failure_node, source_text, generator_payload, make_classifier, make_client,
):
    first = json.dumps(generator_payload)
    updated = "{}" if failure_node == "revalidate" else json.dumps(generator_payload | {"summary": "New"})
    generator = make_client(first, updated)
    judge = make_client(FAIL, ValueError("Judge failed"))
    classifier = make_classifier()
    graph = build_pipeline(classifier, lambda: generator, judge_client_factory=lambda: judge)
    store = RunRepository()

    state = graph.run(PipelineState(source_text), on_update=store.save)

    snapshot = store.get(state.context.run_id, state.context.user_id)
    assert snapshot.status == "failed" and snapshot.current_node == failure_node
    assert snapshot.to_response().status == "FAILED"
    assert snapshot.result is state.result is state.self_check is None
    assert state.generation_calls == 2
    assert state.judge_calls == (1 if failure_node == "revalidate" else 2)
    if failure_node == "revalidate":
        assert state.candidate is None
        assert state.history[-1].metadata["reason"] == "missing"
    else:
        assert state.candidate.summary == "New"
        assert state.history[-1].error == "ValueError: Judge failed"


@pytest.mark.parametrize("node", ["extract", "generate", "self_check"])
def test_execution_errors_are_not_response_defects_or_api_failures(
    node, source_text, generator_payload, make_classifier, make_client,
):
    error = ValueError("unexpected execution error")
    classifier = make_classifier()
    if node == "extract":
        classifier.extract_features.side_effect = error
    generator = make_client(error if node == "generate" else json.dumps(generator_payload))
    judge = make_client(error)
    graph = build_pipeline(classifier, lambda: generator, judge_client_factory=lambda: judge)

    state = graph.run(PipelineState(source_text))

    assert state.stop_reason == "error"
    step = state.history[-1]
    assert step.node == node
    assert step.error == "ValueError: unexpected execution error"
    assert "error_kind" not in step.metadata and "retryable" not in step.metadata
    assert (state.generation_calls, state.judge_calls) == (int(node != "extract"), int(node == "self_check"))


def test_blank_document_stops_at_extract_before_model_calls(make_classifier):
    classifier = make_classifier()
    factory = Mock()
    graph = build_pipeline(classifier, factory)

    state = graph.run(PipelineState(" \n\t "))

    assert state.stop_reason == "error"
    (step,) = state.history
    assert step.node == "extract"
    assert "EmptyInputError" in step.error
    classifier.extract_features.assert_not_called()
    classifier.classify.assert_not_called()
    factory.assert_not_called()


def test_parallel_runs_keep_results_and_failures_separate(
    make_classifier, make_client, api_error, retry_sleep, capsys,
):
    texts = ("Document one.", "Document two.", "Document three.")
    barrier = Barrier(len(texts), timeout=5)
    classifier = make_classifier()

    def create_generator():
        def respond(system, user):
            source = user.split("<user_input>\n", 1)[1].split("\n</user_input>", 1)[0]
            if client.complete.call_count == 1 and user.endswith("</user_input>"):
                barrier.wait()
                if source == texts[2]:
                    raise api_error(503)
            if source == texts[1]:
                return "invalid JSON"
            return json.dumps({"summary": source, "key_points": ["one", "two", "three"], "helpful_response": source})

        client = make_client(respond=respond)
        return client

    def create_judge():
        def respond(system, user):
            payload = json.loads(user)
            assert payload["source"] == payload["result"]["final_answer"]
            return PASS

        return make_client(respond=respond)

    graph = build_pipeline(classifier, create_generator, judge_client_factory=create_judge)
    store = RunRepository()

    def run(item):
        index, source = item
        state = PipelineState(source, context=RunContext(user_id=f"user-{index}"))
        execute_graph(graph, state, store)
        return state

    with graph_logging(None), ThreadPoolExecutor(max_workers=len(texts)) as pool:
        states = list(pool.map(run, enumerate(texts)))

    log = capsys.readouterr().err
    events = [json.loads(line) for line in log.splitlines()]
    assert {e["run_id"] for e in events} == {str(state.context.run_id) for state in states}
    assert len({state.context.run_id for state in states}) == len(texts)
    assert [state.stop_reason for state in states] == ["completed", "error", "completed"]
    assert [(state.generation_calls, state.judge_calls) for state in states] == [(1, 1), (2, 0), (2, 1)]
    assert [len(state.history[3].metadata["api_attempts"]) for state in states] == [1, 1, 2]
    retry_sleep.assert_called_once_with(1)
    assert [state.result.final_answer if state.result else None for state in states] == [texts[0], None, texts[2]]
    assert [[step.node for step in state.history] for state in states] == [
        BASE_PATH, [*BASE_PATH[:-1], *RETRY_PATH[:-1]], BASE_PATH,
    ]
    for index, (state, status) in enumerate(zip(states, ["succeeded", "failed", "succeeded"], strict=True)):
        run_id = state.context.run_id
        run_events = [e for e in events if e["run_id"] == str(run_id)]
        nodes = [e for e in run_events if e["event"] == "node"]
        assert [item["node"] for item in nodes] == [step.node for step in state.history]
        for item, step in zip(nodes, state.history, strict=True):
            assert item["duration_ms"] >= 0 and item["outcome"]
            assert item["transition_reason"] == step.transition_reason
            assert item["next_node"] == step.next_node
        calls = [e for e in run_events if e["event"] == "api_attempt"]
        assert len(calls) == state.generation_calls + state.judge_calls
        generators = [e for e in calls if e["role"] == "generator"]
        if index == 1:
            assert [e["raw_response"] for e in generators] == ["invalid JSON"] * 2
        else:
            assert generators[-1]["output"]["helpful_response"] == texts[index]
            assert nodes[-1]["node"] == "self_check" and nodes[-1]["role"] == "judge"
            assert nodes[-1]["verdict"] == "PASS"
        if index == 2:
            assert generators[0]["raw_response"] is None
            assert calls[-1]["output"] == {"verdict": "PASS", "issues": []}
        assert run_events[-1]["event"] == "run_finished" and run_events[-1]["status"] == status
        snapshot = store.get(run_id, user_id=f"user-{index}")
        assert snapshot.status == status
        assert run_events[-1]["public_status"] == snapshot.to_response().status
        assert snapshot.to_response().status == ("FAILED" if index == 1 else "DONE")
        assert snapshot.to_response().response == state.result
        assert snapshot.result == state.result
        assert snapshot.history == tuple(state.history)
        assert all("raw_response" not in attempt and "output" not in attempt
                   for step in snapshot.history for attempt in step.metadata.get("api_attempts", []))
        assert store.get(run_id, user_id=f"user-{(index + 1) % len(states)}") is None
    assert "Private API error" not in log and texts[1] not in log
    assert any(e.get("prompt_tokens") == 10 and e["completion_tokens"] == 5 for e in events)
