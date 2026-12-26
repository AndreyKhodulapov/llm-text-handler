import json
from unittest.mock import Mock

import pytest

from app.core.errors import ModelResponseError
from app.graph.pipeline import build_pipeline
from app.graph.state import PipelineState, RunSnapshot
from app.models.llm_client import LLMClient


@pytest.mark.parametrize("defect", ["null_message", "list_content"])
@pytest.mark.parametrize("role", ["generator", "judge"])
@pytest.mark.parametrize("recovered", [True, False])
def test_malformed_response_retries_only_affected_role(
    monkeypatch, defect, role, recovered, make_completion, make_classifier, graph_threshold,
    generator_payload, source_text, retry_sleep,
):
    bad = make_completion([])
    if defect == "null_message":
        bad.choices[0].message = None
    corrected = make_completion(json.dumps(generator_payload | {"summary": "Corrected"}))
    sdk = Mock()
    create = sdk.return_value.chat.completions.create
    monkeypatch.setattr("app.models.llm_client.OpenAI", sdk)

    def client():
        return LLMClient(api_key="test-key", base_url="http://localhost:11434/v1", model="test")

    if role == "judge":
        classifier = make_classifier(scores=[0.4] * 4)
        passed = make_completion('{"verdict":"PASS","issues":[]}')
        create.side_effect = [
            make_completion(json.dumps(generator_payload)), bad, passed if recovered else bad,
        ]
    else:
        classifier = make_classifier()
        create.side_effect = [bad, corrected if recovered else bad]

    graph = build_pipeline(classifier, client)
    state = graph.run(PipelineState(source_text))
    snapshot = RunSnapshot.from_state(state, None)
    steps = {step.node: step for step in state.history}
    first = steps["judge" if role == "judge" else "generate"]
    assert first.metadata["error_kind"] == f"{role}_format"
    assert first.metadata["reason"] == "malformed_response"
    retry_sleep.assert_not_called()
    if role == "judge":
        assert state.correction_feedback is None and "build_fallback" not in steps
        assert steps["route_recovery"].next_node == "judge_format_retry"
        assert (state.generation_calls, state.judge_calls) == (1, 2)
        first_input, retry_input = [entry.kwargs["messages"] for entry in create.call_args_list[1:]]
        assert first_input[1] == retry_input[1]
        assert first_input[0] != retry_input[0]
    else:
        assert first.next_node == "build_fallback"
        assert steps["build_fallback"].next_node == "regenerate"
        assert state.generation_calls == 2
        assert not state.force_judge and state.judge_calls == 0

    public = snapshot.to_response()
    if recovered:
        assert snapshot.status == "succeeded" and public.status == "DONE"
        assert public.response.summary == (generator_payload["summary"] if role == "judge" else "Corrected")
    else:
        assert snapshot.status == "failed" and snapshot.failure_reason == f"{role}_format"
        assert snapshot.current_node == ("judge_format_retry" if role == "judge" else "regenerate")
        assert public.status == "PENDING" and public.response is None


def test_judge_cannot_request_another_correction_after_generator_defect(
    make_classifier, make_client, graph_threshold, generator_payload, source_text,
):
    generator = make_client(ModelResponseError("malformed_response", "Bad message"), json.dumps(generator_payload))
    judge = make_client(ModelResponseError("malformed_response", "Bad content"), "invalid JSON")
    classifier = make_classifier(scores=[0.4] * 4)
    graph = build_pipeline(classifier, lambda: generator, judge_client_factory=lambda: judge)

    state = graph.run(PipelineState(source_text))
    snapshot = RunSnapshot.from_state(state, None)

    assert (state.generation_calls, state.judge_calls) == (2, 2)
    assert snapshot.status == "failed" and snapshot.failure_reason == "judge_format"
    assert snapshot.current_node == "judge_corrected_format_retry"
    assert snapshot.to_response().status == "PENDING" and snapshot.to_response().response is None
