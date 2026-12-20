"""From the project root: .venv/bin/python -m experiments.routing.few_shot"""
import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from routing import select_instructions
from schemas import TextResult

from .run import MODEL, ROOT, SETTINGS, generate, ollama, prepare_cases

LOCAL = ROOT / "experiments/local"
CONTROL = LOCAL / "routing_20261220T145717577167Z.json"
EXAMPLES = Path(__file__).with_name("examples.json")
BY_ROUTE = {
    ("meeting", "neutral"): ("meeting",),
    ("support", "neutral"): ("support", "clarification"),
}


def example_block(example):
    answer = TextResult.model_validate(example["output"])
    fields = (answer.summary, *answer.key_points, answer.helpful_response)
    if any(len(s.split()) > n for s, n in zip(fields, (40, 20, 20, 20, 60))):
        raise ValueError("Example exceeds V2 word limits")
    return f'\n\nПример входа\n{example["input"]}\n\nПример ответа\n{answer.model_dump_json()}'


def check_control(cases, model, version):
    control = json.loads(CONTROL.read_text(encoding="utf-8"))
    if (control["settings"] != SETTINGS or control["ollama"] != version
            or control["model"]["digest"] != model["digest"]
            or model["details"]["quantization_level"] != "Q4_K_M"):
        raise ValueError("Ollama, model or settings changed. Refresh the control first.")
    if set(control["cases"]) != {name for name, _, _ in cases}:
        raise ValueError("Different control sample")
    for name, prepared, _ in cases:
        case = control["cases"][name]
        if (case["prepared"] != prepared.model_dump()
                or case["instructions"] != asdict(select_instructions(prepared.classification))
                or "error" in case["runs"]["v2_routed"]):
            raise ValueError(f"Incompatible control for {name}")
    return control


def main():
    cases = list(prepare_cases())
    model = next(m for m in ollama("tags")["models"] if m["name"] == MODEL)
    version = ollama("version")
    control = check_control(cases, model, version)
    examples = json.loads(EXAMPLES.read_text(encoding="utf-8"))
    blocks = {key: example_block(value) for key, value in examples.items()}
    now = datetime.now(UTC)
    output = LOCAL / f"few_shot_{now:%Y%m%dT%H%M%S%fZ}.json"
    report = {
        "started_at": now.isoformat(), "model": model, "settings": SETTINGS,
        "ollama": version, "control_file": CONTROL.name, "examples": examples, "cases": {},
    }
    jobs = []
    for name, prepared, expected in cases:
        labels = prepared.classification
        variants = BY_ROUTE.get((labels.category, labels.sentiment), ())
        source = control["cases"][name]
        report["cases"][name] = {
            "expected": expected, "prepared": prepared.model_dump(),
            "instructions": source["instructions"], "control": source["runs"]["v2_routed"],
            "variants": variants, "runs": {},
        }
        for key in variants:
            jobs.append((name, prepared, key))

    print(output, flush=True)
    ollama("chat", {**SETTINGS, "messages": []})
    for name, prepared, key in jobs:
        system = prepared.system_prompt + blocks[key]
        run = generate(system, prepared)
        run["system_prompt"] = system
        run["loaded_bytes"] = next(m["size"] for m in ollama("ps")["models"] if m["name"] == MODEL)
        report["cases"][name]["runs"][key] = run
        temp = output.with_suffix(".tmp")
        temp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temp.replace(output)
        print(name, key, run["seconds"], run.get("within_limits", "invalid"), flush=True)


if __name__ == "__main__":
    main()
