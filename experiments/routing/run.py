"""From the project root: .venv/bin/python -m experiments.routing.run"""
import json
from dataclasses import asdict
from datetime import UTC, datetime
from http.client import HTTPConnection
from pathlib import Path
from time import perf_counter

from pydantic import ValidationError

from app.graph.prompts import SEMANTIC, build_v2_routed
from app.graph.routing import select_instructions
from app.graph.schemas import ClassificationResult, PreparedPrompt, StructuredTextResult, TextResult
from experiments.utils import read_document

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "experiments/classification"
CASES = (
    "demo_meeting", "my_meeting", "demo_support", "my_support", "mixed_language",
    "my_unclear", "complaint_emotional", "feedback_mixed", "sales_selection", "one_fact",
)
MODEL = "qwen3:4b"
SETTINGS = {
    "model": MODEL, "think": False, "stream": False, "format": "json",
    "options": {"temperature": 0, "seed": 42, "num_ctx": 4096, "num_predict": 1024},
}


def ollama(endpoint, payload=None):
    connection = HTTPConnection("127.0.0.1", 11434, timeout=300)
    try:
        body = json.dumps(payload).encode() if payload is not None else None
        connection.request("POST" if body else "GET", "/api/" + endpoint, body,
                           {"Content-Type": "application/json"})
        response = connection.getresponse()
        data = json.load(response)
        if response.status != 200 or "error" in data:
            raise RuntimeError(data)
        return data
    finally:
        connection.close()


def prepare_cases():
    reports = {}
    for label, version in (("category", "e7"), ("sentiment", "e6"), ("intent", "i1_threshold")):
        reports[label] = json.loads(read_document(DATA / f"{version}.json"))["results"]
    expected = json.loads(read_document(DATA / "expected.json"))
    for stem in CASES:
        name = stem + ".txt"
        text = read_document(ROOT / "sample_inputs" / name)
        labels = ClassificationResult(**{
            key: results[name][key]
            for label, results in reports.items()
            for key in (label, label + "_scores")
        })
        routed = build_v2_routed(labels)
        prepared = PreparedPrompt(classification=labels, system_prompt=routed.system_prompt,
                                  user_prompt=routed.render(text))
        if prepared.user_prompt != SEMANTIC.render(text):
            raise ValueError(f"Different user messages for {name}")
        yield name, prepared, expected[name]


def generate(system, prepared):
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": prepared.user_prompt}]
    start = perf_counter()
    response = ollama("chat", {**SETTINGS, "messages": messages})
    elapsed = perf_counter() - start
    if response["model"] != MODEL or response["message"].get("thinking"):
        raise RuntimeError("Unexpected model or thinking mode")
    record = {"seconds": round(elapsed, 3), "response": response}
    if response.get("done_reason") != "stop":
        return {**record, "error": "Incomplete generation"}
    return {**record, **validate_answer(response["message"]["content"], prepared.classification)}


def validate_answer(content: str, classification: ClassificationResult) -> dict:
    try:
        text = TextResult.model_validate_json(content)
        result = StructuredTextResult(
            summary=text.summary, key_points=text.key_points, final_answer=text.helpful_response,
            category=classification.category, sentiment=classification.sentiment,
        )
    except ValidationError as exc:
        return {"error": exc.errors(include_input=False, include_url=False)}
    sizes = [len(s.split()) for s in (text.summary, *text.key_points, text.helpful_response)]
    return {"result": result.model_dump(), "words": sizes,
            "within_limits": all(n <= limit for n, limit in zip(sizes, (40, 20, 20, 20, 60)))}


def main():
    cases = list(prepare_cases())
    model = next(m for m in ollama("tags")["models"] if m["name"] == MODEL)
    now = datetime.now(UTC)
    output = ROOT / "experiments/local" / f"routing_{now:%Y%m%dT%H%M%S%fZ}.json"
    output.parent.mkdir(exist_ok=True)
    print(output, flush=True)
    report = {"started_at": now.isoformat(), "ollama": ollama("version"), "model": model,
              "settings": SETTINGS, "baseline": SEMANTIC.system_prompt, "cases": {}}
    # Load the model without generating a response.
    ollama("chat", {**SETTINGS, "messages": []})
    for i, (name, prepared, expected) in enumerate(cases):
        case = {"expected": expected, "prepared": prepared.model_dump(),
                "instructions": asdict(select_instructions(prepared.classification)), "runs": {}}
        report["cases"][name] = case
        variants = [("v2", SEMANTIC.system_prompt), ("v2_routed", prepared.system_prompt)]
        if i % 2:
            variants.reverse()
        for version, system in variants:
            run = generate(system, prepared)
            case["runs"][version] = run
            loaded = next((m for m in ollama("ps")["models"] if m["name"] == MODEL), {})
            run["loaded_bytes"] = loaded.get("size")
            temp = output.with_suffix(".tmp")
            temp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            temp.replace(output)
            print(name, version, run["seconds"], run.get("within_limits", "invalid"), flush=True)


if __name__ == "__main__":
    main()
