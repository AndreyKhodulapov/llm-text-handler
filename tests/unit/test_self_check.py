import json

from app.graph.schemas import StructuredTextResult
from app.graph.self_check import judge_input


def test_self_check_includes_all_fields_and_full_source(source_text, generator_payload, labels):
    result = StructuredTextResult.from_response(json.dumps(generator_payload), labels)
    payload = json.loads(judge_input(source_text, result))

    assert payload == {
        "source": source_text,
        "result": {
            "summary": result.summary,
            "key_points": result.key_points,
            "final_answer": generator_payload["helpful_response"],
            "category": result.category,
            "sentiment": result.sentiment,
        },
    }
