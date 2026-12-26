"""Offline experiment 5.5. Run from the repository root with -m experiments.self_check.run."""
import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass
from functools import cache
from itertools import combinations_with_replacement
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LABELS = ("GOOD", "INCOMPLETE", "INCORRECT")
DECISIONS = ("PASS", "REVIEW", "REJECT")
METRICS = ("precision", "recall", "jaccard")
VARIANTS = ["A", "B", *(f"{mode}-{m}" for mode in "CD" for m in METRICS), "E"]
GRID = [i / 20 for i in range(21)]


@dataclass(frozen=True)
class Scores:
    added: tuple[int, ...]
    missing: tuple[int, ...]
    precision: float | None
    recall: float | None
    jaccard: float | None


# Keep negations such as "не", "нет" and "без" for the self-check.
_STOP_WORDS = frozenset({
    "а", "бы", "в", "для", "до", "же", "за", "и", "из", "или", "к", "ли",
    "на", "но", "о", "об", "от", "по", "под", "при", "с", "у", "что", "чтобы",
    "a", "an", "and", "at", "by", "for", "from", "in", "of", "on", "or",
    "the", "to", "with",
})


@cache
def _morph():
    from pymorphy3 import MorphAnalyzer

    return MorphAnalyzer()


def _extract_numbers(text: str) -> frozenset[int]:
    return frozenset(int(digits) for digits in re.findall(r"\d+", text))


def _extract_lemmas(text: str) -> frozenset[str]:
    words = set(re.findall(r"[а-яё]+|[a-z]+", text.lower()))
    lemmas = set()
    for word in words:
        lemma = word if word.isascii() else _morph().parse(word)[0].normal_form
        if lemma not in _STOP_WORDS:
            lemmas.add(lemma)
    return frozenset(lemmas)


def measure(source, answer):
    source_numbers, answer_numbers = _extract_numbers(source), _extract_numbers(answer)
    source_lemmas, answer_lemmas = _extract_lemmas(source), _extract_lemmas(answer)
    common = len(source_lemmas & answer_lemmas)
    union = source_lemmas | answer_lemmas
    return Scores(
        tuple(sorted(answer_numbers - source_numbers)),
        tuple(sorted(source_numbers - answer_numbers)),
        common / len(answer_lemmas) if answer_lemmas else None,
        common / len(source_lemmas) if source_lemmas else None,
        common / len(union) if union else None,
    )


@dataclass(frozen=True)
class Row:
    report: str
    doc: str
    label: str
    switched: bool
    scores: Scores
    has_example: bool | None
    source: str
    answer: str


def annotated_responses(graph):
    annotations = json.loads((HERE / "annotations.json").read_text(encoding="utf-8"))
    for report, notes in annotations.items():
        if report.startswith("graph_") != graph:
            continue
        path = HERE.parent / ("local" if graph else "api") / report
        data = json.loads(path.read_text(encoding="utf-8"))
        if graph:
            records = data["attempts"]
        else:
            records = data if isinstance(data, list) else data["results"]
        if sorted(Path(r["file"]).stem for r in records) != sorted(notes):
            raise ValueError(f"Разметка не соответствует {report}")
        for record in records:
            doc = Path(record["file"]).stem
            note = notes[doc]
            result = record["result"] if graph else record
            if len(result["key_points"]) != 3 or note["label"] not in LABELS:
                raise ValueError(f"{report} / {doc}")
            yield report, doc, note, record, result


def load(graph):
    for report, doc, note, record, result in annotated_responses(graph):
        source = (ROOT / "sample_inputs" / f"{doc}.txt").read_text(encoding="utf-8")
        answer = " ".join([result["summary"], *result["key_points"]])
        expected = "en" if doc == "english_request" else "ru"
        has_example = "Пример входа" in record["prepared"]["system_prompt"] if graph else None
        yield Row(report, doc, note["label"], note["language"] != expected,
                  measure(source, answer), has_example, source, answer)


@dataclass(frozen=True)
class Rule:
    variant: str
    low: float = 0
    high: float = 1

    def decide(self, s):
        # Preserve the baseline from 7a14f13 even after step 5.6 changes self_check.py.
        empty = s.precision is None or s.recall is None
        mode, _, metric = self.variant.partition("-")
        if mode == "A":
            if s.added or (not empty and s.jaccard == 0):
                return "REJECT"
            return "PASS" if not s.missing and s.jaccard == 1 else "REVIEW"
        if mode == "F":
            if empty or s.added or s.missing:
                return "REVIEW"
            return "PASS" if min(s.precision, s.recall) >= self.high else "REVIEW"
        if mode != "C":
            if s.added:
                return "REJECT"
            if s.missing:
                return "REVIEW"
            if mode == "B":
                return "PASS"
        if empty:
            return "REVIEW"
        values = (s.precision, s.recall) if mode == "E" else (getattr(s, metric),)
        if max(values) < self.low:
            return "REJECT"
        return "PASS" if min(values) >= self.high else "REVIEW"


def matrix(rows, rule):
    return Counter((row.label, rule.decide(row.scores)) for row in rows)


def rank(counts, rule):
    return (
        counts["INCORRECT", "PASS"], counts["GOOD", "REJECT"], counts["INCOMPLETE", "PASS"],
        sum(counts[label, "REVIEW"] for label in LABELS), counts["INCOMPLETE", "REJECT"],
        -rule.high, rule.low,
    )


def fit(rows, variant):
    if variant in ("A", "B"):
        return Rule(variant)
    rules = (Rule(variant, low, high) for low, high in combinations_with_replacement(GRID, 2))
    return min(rules, key=lambda rule: rank(matrix(rows, rule), rule))


def show(name, counts):
    cells = [" / ".join(str(counts[label, d]) for d in DECISIONS) for label in LABELS]
    totals = [sum(counts[label, d] for label in LABELS) for d in DECISIONS]
    accuracy = [
        f"{counts[label, decision]}/{n}" if n else "—"
        for label, decision, n in (("GOOD", "PASS", totals[0]), ("INCORRECT", "REJECT", totals[2]))
    ]
    print(name, *cells, " / ".join(map(str, totals)), *accuracy,
          f"{totals[1] / sum(totals):.1%}", sep=" | ")


def describe(rows, details):
    for version in sorted({r.report.split("_")[0] for r in rows}):
        group = [r for r in rows if r.report.startswith(version + "_")]
        switched = [r.doc for r in group if r.switched]
        print(version, "смена языка", f"{len(switched)}/{len(group)}", *switched)
    for flag in (True, False):
        group = [r for r in rows if r.has_example is flag]
        if group:
            print("Граф с примером" if flag else "Граф без примера",
                  "смена языка", f"{sum(r.switched for r in group)}/{len(group)}")
    for label in LABELS:
        group = [r.scores for r in rows if r.label == label]
        print(label, len(group), "добавления", sum(bool(s.added) for s in group),
              "пропуски", sum(bool(s.missing) for s in group))
        for metric in METRICS:
            values = [v for s in group if (v := getattr(s, metric)) is not None]
            if values:
                print(metric, "min/median/max", *(round(f(values), 3) for f in (min, median, max)))
    if details:
        for r in rows:
            print(r.report, r.doc, r.label, r.scores, sep=" | ")


def evaluate(rows, rules):
    print("PASS / REVIEW / REJECT для каждого класса")
    print("Вариант | GOOD | INCOMPLETE | INCORRECT | Всего | Точность PASS | Точность REJECT | Доля REVIEW")
    for rule in rules:
        show(rule, matrix(rows, rule))


def cross_validate(rows):
    print("Переподбор без одного документа, итог на исключённых ответах")
    docs = sorted({r.doc for r in rows})
    print("Порядок документов", *docs)
    for variant in VARIANTS[2:]:
        total = Counter()
        thresholds = []
        for doc in docs:
            rule = fit([r for r in rows if r.doc != doc], variant)
            thresholds.append(f"{rule.low}/{rule.high}")
            total.update(matrix([r for r in rows if r.doc == doc], rule))
        show(variant, total)
        print(*thresholds)


def probe_pairs():
    return [
        ("процент", "Скачано 70%", "Скачано 7:0%"),
        ("диапазон", "Цена выросла на 12–15%", "Цена выросла на 12-1:5%"),
        ("разряды", "Бюджет 1 500 рублей", "Бюджет 1500 рублей"),
        ("даты", "Пробный запуск 25 марта, финальный 1 апреля",
         "Пробный запуск 1 апреля, финальный 25 марта"),
        ("исполнители", "Иванов уточнит сроки, Петрова подготовит план",
         "Петрова уточнит сроки, Иванов подготовит план"),
        ("отрицание", "Письмо не пришло", "Письмо пришло"),
        ("повтор не", "Письмо не пришло, ссылка не работает", "Письмо пришло, ссылка не работает"),
        ("пересказ", "Курьер доставил посылку вовремя", "Отправление привезли в срок"),
        ("перевод", "Библиотека закрыта 22 декабря", "The library is closed on December 22"),
        ("нет слов", "70%", "70%"),
        ("нет слов в ответе", "Готово 70%", "70%"),
        ("нет слов в исходнике", "70%", "Готово 70%"),
    ]


def probes(rules):
    print("Искусственные пары", *(rule.variant for rule in rules))
    for name, source, answer in probe_pairs():
        scores = measure(source, answer)
        print(name, scores, *(rule.decide(scores) for rule in rules))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-only", action="store_true", help="Без локального отчёта графа")
    parser.add_argument("--details", action="store_true", help="Метрики по каждому ответу")
    args = parser.parse_args()
    train = list(load(graph=False))
    describe(train, args.details)
    rules = [fit(train, variant) for variant in VARIANTS]
    # Exploratory ablation of E, specified after inspecting the historical sample.
    rules.append(Rule("F", high=0.90))
    evaluate(train, rules)
    cross_validate(train)
    probes(rules)
    if not args.api_only:
        control = list(load(graph=True))
        describe(control, args.details)
        evaluate(control, rules)


if __name__ == "__main__":
    main()
