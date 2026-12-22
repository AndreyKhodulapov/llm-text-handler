"""5.5.1 · Офлайн-проверка фильтров G1–H2 на сохранённых ответах."""
import argparse
import json
import sqlite3
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from pathlib import Path
from statistics import median
from time import perf_counter

from .run import GRID, LABELS, Scores, load, measure, probe_pairs

MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
REVISION = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
BATCH_SIZE = 8
VARIANTS = {128: ("G1",), 256: ("G2", "H1", "H2")}


def encode(texts, tokenizer, model, limit, batch_size=BATCH_SIZE, save_batch=None):
    import torch

    vectors = {}
    started = perf_counter()
    with torch.inference_mode():
        for i in range(0, len(texts), batch_size):
            batch_started = perf_counter()
            batch = texts[i:i + batch_size]
            inputs = tokenizer(batch, padding=True, truncation=True, max_length=limit, return_tensors="pt")
            hidden = model(**inputs).last_hidden_state
            # Reproduce the pinned Sentence Transformers mean pooling, excluding padding.
            mask = inputs["attention_mask"].unsqueeze(-1)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
            batch_vectors = dict(zip(batch, torch.nn.functional.normalize(pooled, dim=1), strict=True))
            if save_batch is not None:
                save_batch(batch_vectors)
                print(f"Сохранено {i + len(batch)}/{len(texts)} | батч {perf_counter() - batch_started:.3f} с")
            else:
                vectors.update(batch_vectors)
    print(f"Кодирование {len(texts)} уникальных текстов, лимит {limit} токенов: {perf_counter() - started:.3f} с")
    return vectors


def load_tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)


def load_model():
    from transformers import AutoModel

    model = AutoModel.from_pretrained(MODEL, revision=REVISION, local_files_only=True, use_safetensors=True)
    return model.cpu().eval()


def text_id(text):
    return sha256(text.encode("utf-8")).hexdigest()


def read_cache(cache, limit):
    return dict(cache.execute(
        "SELECT text_id, vector FROM embeddings WHERE model = ? AND revision = ? AND token_limit = ?",
        (MODEL, REVISION, limit),
    ))


def encode_missing(cache, texts, limit, batch_size, max_texts):
    cached = read_cache(cache, limit)
    pending = [text for text in texts if text_id(text) not in cached]
    print(f"Лимит {limit} токенов | сохранено ранее {len(texts) - len(pending)}/{len(texts)}")
    if not pending:
        return

    started = perf_counter()
    tokenizer = load_tokenizer()
    tokenizer_seconds = perf_counter() - started
    if max_texts is not None:
        lengths = tokenizer(pending, truncation=False, return_length=True, verbose=False)["length"]
        longest = sorted(zip(lengths, pending, strict=True), key=lambda item: item[0], reverse=True)[:max_texts]
        pending = [text for _, text in longest]
        print(f"Выбрано {len(pending)} текстов | длина до обрезки {longest[-1][0]}–{longest[0][0]} токенов")

    started = perf_counter()
    model = load_model()
    print(f"Загрузка токенизатора и модели: {tokenizer_seconds + perf_counter() - started:.3f} с")

    def save_batch(vectors):
        with cache:
            cache.executemany("INSERT OR IGNORE INTO embeddings VALUES (?, ?, ?, ?, ?)", (
                (MODEL, REVISION, limit, text_id(text), json.dumps(vector.tolist(), allow_nan=False))
                for text, vector in vectors.items()
            ))

    encode(pending, tokenizer, model, limit, batch_size, save_batch)


@dataclass(frozen=True)
class Rule:
    variant: str
    cosine: float | None
    recall: float | None = None

    def accepts(self, scores: Scores, similarity: float) -> bool:
        if self.cosine is None or not isfinite(similarity) or similarity < self.cosine:
            return False
        if self.variant in ("H1", "H2") and (scores.added or scores.missing):
            return False
        return self.recall is None or (scores.recall is not None and scores.recall >= self.recall)


def fit(rows, variant):
    """Maximize GOOD passes without any INCOMPLETE or INCORRECT passes on training rows."""
    best = Rule(variant, None)
    best_count = 0
    # Descending thresholds break ties in favor of higher cosine, then higher recall.
    thresholds = sorted({sim for row, sim in rows if row.label == "GOOD"}, reverse=True)
    recalls = sorted(GRID[1:], reverse=True) if variant == "H2" else [None]
    for threshold in thresholds:
        for recall in recalls:
            rule = Rule(variant, threshold, recall)
            passed = [row.label for row, sim in rows if rule.accepts(row.scores, sim)]
            if len(passed) > best_count and all(label == "GOOD" for label in passed):
                best, best_count = rule, len(passed)
    return best


def decisions(rows, rule):
    return Counter((row.label, rule.accepts(row.scores, sim)) for row, sim in rows)


def show(name, counts):
    good, incomplete, incorrect = (counts[label, True] for label in LABELS)
    passed = good + incomplete + incorrect
    total = counts.total()
    precision = f"{good / passed:.1%}" if passed else "—"
    print(f"{name} | PASS {passed}/{total} ({passed / total:.1%}) | REVIEW {total - passed} | "
          f"точность PASS {precision} | INCOMPLETE в PASS {incomplete} | INCORRECT в PASS {incorrect}")


def cross_validate(train, variant, details):
    counts = Counter()
    for doc in sorted({row.doc for row, _ in train}):
        rule = fit([(row, sim) for row, sim in train if row.doc != doc], variant)
        held_out = [(row, sim) for row, sim in train if row.doc == doc]
        counts.update(decisions(held_out, rule))
        if details:
            print("Исключённый документ", doc, rule)
    show(f"{variant} по исключённым документам", counts)


def describe(name, rows, rules, details):
    print(name, len(rows))
    for label in LABELS:
        values = [sim for row, sim in rows if row.label == label]
        if values:
            print(label, len(values), "cosine min/median/max", min(values), median(values), max(values))
    for rule in rules:
        show(rule.variant, decisions(rows, rule))
    if details:
        for row, sim in rows:
            print(row.report, row.doc, row.label, sim, *verdicts(rules, row.scores, sim), sep=" | ")


def verdicts(rules, scores, sim):
    return [rule.variant + (" PASS" if rule.accepts(scores, sim) else " REVIEW") for rule in rules]


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Укажите целое число больше нуля")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-only", action="store_true", help="Без локального отчёта графа")
    parser.add_argument("--details", action="store_true", help="Вывести решения по ответам и пороги по разбиениям")
    parser.add_argument("--batch-size", type=positive_int, default=BATCH_SIZE, help="Размер батча кодирования")
    parser.add_argument("--threads", type=positive_int, help="Число потоков PyTorch для операций на CPU")
    parser.add_argument("--cache", type=Path, help="Путь к локальному файлу SQLite с эмбеддингами")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--encode-limit", type=int, choices=VARIANTS, help="Сохранить векторы для одного лимита")
    mode.add_argument("--evaluate-only", action="store_true", help="Подсчитать метрики по сохранённым векторам")
    parser.add_argument("--max-texts", type=positive_int, help="Взять указанное число самых длинных текстов без вектора")
    args = parser.parse_args()
    if bool(args.cache) != bool(args.encode_limit or args.evaluate_only):
        parser.error("Укажите --cache вместе с --encode-limit или --evaluate-only.")
    if args.max_texts is not None and args.encode_limit is None:
        parser.error("Флаг --max-texts требует --encode-limit.")
    train = list(load(graph=False))
    try:
        control = [] if args.api_only else list(load(graph=True))
    except FileNotFoundError as exc:
        parser.error(f"Нет файла {exc.filename}. Для запуска без контроля укажите --api-only.")
    probes = probe_pairs()
    texts = [text for row in train + control for text in (row.source, row.answer)]
    texts.extend(text for _, source, answer in probes for text in (source, answer))
    unique = list(dict.fromkeys(texts))

    import torch

    if args.threads is not None:
        torch.set_num_threads(args.threads)
        torch.set_num_interop_threads(1)

    print(f"{MODEL} {REVISION} | CPU | батч {args.batch_size} | потоки {torch.get_num_threads()}")
    if args.encode_limit is not None:
        args.cache.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(args.cache)) as cache:
            cache.execute("""
                CREATE TABLE IF NOT EXISTS embeddings (
                    model TEXT, revision TEXT, token_limit INTEGER, text_id TEXT, vector TEXT NOT NULL,
                    PRIMARY KEY (model, revision, token_limit, text_id)
                )
            """)
            encode_missing(cache, unique, args.encode_limit, args.batch_size, args.max_texts)
        return

    if args.evaluate_only:
        if not args.cache.is_file():
            parser.error(f"Нет кеша эмбеддингов {args.cache}.")
        with closing(sqlite3.connect(args.cache)) as cache:
            cached_by_limit = {limit: read_cache(cache, limit) for limit in VARIANTS}
        for limit, cached in cached_by_limit.items():
            missing = sum(text_id(text) not in cached for text in unique)
            if missing:
                parser.error(f"В кеше нет {missing} из {len(unique)} векторов для лимита {limit}.")
    else:
        started = perf_counter()
        tokenizer, model = load_tokenizer(), load_model()
        print(f"Загрузка токенизатора и модели: {perf_counter() - started:.3f} с")

    for limit, variants in VARIANTS.items():
        if args.evaluate_only:
            cached = cached_by_limit[limit]
            vectors = {text: torch.tensor(json.loads(cached[text_id(text)]), dtype=torch.float32) for text in unique}
        else:
            vectors = encode(unique, tokenizer, model, limit, args.batch_size)

        def cosine(source, answer):
            return vectors[source].dot(vectors[answer]).item()

        history = [(row, cosine(row.source, row.answer)) for row in train]
        rules = [fit(history, variant) for variant in variants]
        print("Пороги по V0–V3", *rules)
        describe("V0–V3", history, rules, args.details)
        for variant in variants:
            cross_validate(history, variant, args.details)
        if control:
            graph = [(row, cosine(row.source, row.answer)) for row in control]
            describe("Граф", graph, rules, args.details)
        for name, source, answer in probes:
            sim = cosine(source, answer)
            print("Пара", name, sim, *verdicts(rules, measure(source, answer), sim), sep=" | ")


if __name__ == "__main__":
    main()
