"""Офлайн-проверка NLI на сохранённых ответах генератора."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter

from app.graph.schemas import StructuredTextResult
from app.models.classifier import CATEGORY_MODEL, CATEGORY_REVISION
from experiments.utils import read_document

from .nli import load_model, score_pair
from .run import ROOT, annotated_responses

MODES = ("combined", "min_fields")
FIXED_THRESHOLDS = (0.50, 0.80, 0.90, 0.95, 0.99)


def score_response(model, tokenizer, source, result):
    fields = [result["summary"], *result["key_points"]]
    started = perf_counter()
    combined = score_pair(model, tokenizer, source, " ".join(fields))
    combined_ms = (perf_counter() - started) * 1000
    started = perf_counter()
    field_scores = [score_pair(model, tokenizer, source, field) for field in fields]
    fields_ms = (perf_counter() - started) * 1000
    return {
        "combined": combined, "min_fields": min(field_scores), "fields": field_scores,
        "combined_ms": combined_ms, "min_fields_ms": fields_ms,
    }


def passes(row, mode, threshold):
    return threshold is not None and row[mode] >= threshold


def fit(rows, mode):
    # Keep all reachable GOOD passes above the highest historical error.
    highest_error = max((row[mode] for row in rows if row["human"] != "GOOD"), default=-1.0)
    return min((row[mode] for row in rows if row["human"] == "GOOD" and row[mode] > highest_error),
               default=None)


def check_history(rows):
    docs = sorted({row["doc"] for row in rows})
    print(f"История · {len(rows)} ответов, {len(docs)} исходников · {dict(Counter(r['human'] for r in rows))}")
    thresholds = {}
    for mode in MODES:
        held_out_pass = Counter()
        fold_thresholds = {}
        for doc in docs:
            threshold = fit([row for row in rows if row["doc"] != doc], mode)
            fold_thresholds[doc] = threshold
            held_out_pass.update(row["human"] for row in rows
                                 if row["doc"] == doc and passes(row, mode, threshold))
        thresholds[mode] = fit(rows, mode)
        in_sample = Counter(row["human"] for row in rows if passes(row, mode, thresholds[mode]))
        print(mode, "PASS на исключённых исходниках", dict(held_out_pass), "пороги", fold_thresholds)
        print(mode, "зафиксированный порог", thresholds[mode], "PASS на всей истории", dict(in_sample))
    return thresholds


def judge_outcome(history, doc):
    """Return the recorded Judge outcome and only the time spent in that node."""
    judges = {"judge", "judge_retry", "judge_format_retry", "judge_corrected_format_retry"}
    checks = judges | {"self_check", "self_check_retry"}
    step = next((item for item in reversed(history) if item["node"] in checks), None)
    if step is None:
        raise ValueError(f"Для {doc} отсутствует сохранённая проверка")

    # Older graphs recorded Judge in self_check, even on the edge to END.
    metadata = step.get("metadata", {})
    outcome = metadata.get("verdict") or metadata.get("error_kind")
    if outcome:
        return outcome, step["duration_ms"]
    failed = step.get("error") or step.get("transition_reason") == "error"
    if step["node"] in judges:
        if failed:
            return "judge_error", step["duration_ms"]
        raise ValueError(f"Для {doc} отсутствует вердикт или ошибка Judge")
    if failed:
        return "self_check_error", 0.0
    if step.get("next_node") == "END":
        return "skipped", 0.0
    raise ValueError(f"Для {doc} отсутствует ожидаемый узел Judge")


def graph_responses(report_path, review_path):
    with review_path.open(encoding="utf-8", newline="") as file:
        reviews = list(csv.DictReader(file, delimiter="\t"))
    labels = {Path(row["file"]).stem: row["human"] for row in reviews}
    if len(labels) != len(reviews) or not set(labels.values()) <= {"PASS", "FAIL"}:
        raise ValueError(f"Некорректная ручная разметка в {review_path}")
    attempts = json.loads(report_path.read_text(encoding="utf-8"))["attempts"]
    valid = [attempt for attempt in attempts if attempt.get("result") is not None]
    all_docs = [Path(row["file"]).stem for row in attempts]
    if len(set(all_docs)) != len(all_docs) or set(labels) != {Path(row["file"]).stem for row in valid}:
        raise ValueError(f"Разметка не соответствует валидным ответам в {report_path}")
    excluded = [attempt["file"] for attempt in attempts if attempt.get("result") is None]
    print(f"{report_path.name} · {len(valid)}/{len(attempts)} валидных ответов · без результата: {excluded}")
    for attempt in valid:
        doc = Path(attempt["file"]).stem
        generations = attempt.get("generations")
        prepared = generations[0]["prepared"] if generations else attempt["prepared"]
        _, marker, document = prepared["user_prompt"].partition("\n<user_input>\n")
        # Reports predating generations may only have the corrective prompt.
        source, end, suffix = document.rpartition("\n</user_input>")
        if not marker or not end or (suffix and not suffix.startswith("\n\n{")):
            raise ValueError(f"В сохранённом промпте {doc} отсутствует блок исходного текста")
        result = StructuredTextResult.model_validate(attempt["result"]).model_dump()
        judge, judge_ms = judge_outcome(attempt["history"], doc)
        yield doc, source, result, labels[doc], judge, judge_ms


def show_graph(rows, thresholds):
    if not rows:
        return
    print("Ручная разметка", dict(Counter(row["human"] for row in rows)),
          "| Judge", dict(Counter((row["human"], row["judge"]) for row in rows)))
    for mode in MODES:
        elapsed = sum(row[f"{mode}_ms"] for row in rows)
        med = median(row[f"{mode}_ms"] for row in rows)
        print(f"{mode} | NLI {elapsed / 1000:.3f} с | медиана {med:.1f} мс")
        for threshold in (thresholds[mode], *FIXED_THRESHOLDS):
            skipped = [row for row in rows if passes(row, mode, threshold)]
            counts = Counter((row["seen"], row["human"]) for row in skipped)
            judge_ms = sum(row["judge_ms"] for row in skipped)
            judge = Counter(row["judge"] for row in skipped if row["human"] == "FAIL")
            print(f"  порог {threshold} | пропуск {len(skipped)}/{len(rows)} | {dict(counts)} | "
                  f"Judge на пропущенных FAIL {dict(judge)} | время Judge {judge_ms / 1000:.3f} с | "
                  f"разница {(judge_ms - elapsed) / 1000:+.3f} с")
    print("file | seen | human | judge | judge_ms | combined | summary | point1 | point2 | point3 | final")
    for row in rows:
        scores = " | ".join(f"{score:.8f}" for score in (row["combined"], *row["fields"], row["final"]))
        print(row["doc"], row["seen"], row["human"], row["judge"], f"{row['judge_ms']:.1f}",
              scores, sep=" | ")


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", nargs=2, action="append", required=True, type=Path,
                        metavar=("REPORT_JSON", "REVIEW_TSV"), help="Сохранённый прогон и ручная разметка")
    args = parser.parse_args()
    started = perf_counter()
    model, tokenizer = load_model()
    print(f"{CATEGORY_MODEL} {CATEGORY_REVISION} | CPU | 1 поток | батч 1 | "
          f"загрузка {perf_counter() - started:.3f} с")

    history = []
    sources = set()
    with torch.inference_mode():
        for _, doc, note, _, result in annotated_responses(graph=False):
            source = read_document(ROOT / "sample_inputs" / f"{doc}.txt")
            sources.add(source)
            history.append(dict(doc=doc, human=note["label"],
                                **score_response(model, tokenizer, source, result)))
        thresholds = check_history(history)
        for report, review in args.graph:
            rows = []
            for doc, source, result, label, judge, judge_ms in graph_responses(report, review):
                try:
                    scores = score_response(model, tokenizer, source, result)
                    final = score_pair(model, tokenizer, source, result["final_answer"])
                except ValueError as exc:
                    # An overlong pair that failed self_check can also fail during replay.
                    if judge != "self_check_error":
                        raise
                    print(f"{doc} | {judge} | Judge {judge_ms:.1f} мс | исключён из расчёта NLI: {exc}")
                    continue
                rows.append(dict(doc=doc, seen=source in sources, human=label,
                                 judge=judge, judge_ms=judge_ms, final=final, **scores))
            show_graph(rows, thresholds)


if __name__ == "__main__":
    main()
