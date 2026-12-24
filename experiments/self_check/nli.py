"""5.5.2а · Офлайн-проверка BGE-M3 на искусственных парах перед Judge."""
import argparse
import json
import math
import resource
import sys
from pathlib import Path
from time import perf_counter

from app.models.classifier import CATEGORY_MODEL, CATEGORY_REVISION
from .run import probe_pairs


def probes():
    data = json.loads(Path(__file__).with_name("nli_probes.json").read_text(encoding="utf-8"))
    controls = data["controls"]
    for name, source, hypothesis in probe_pairs():
        yield name, source, hypothesis, controls.pop(name, None)
    if controls:
        raise ValueError(f"Нет исходных пар для {list(controls)}")
    for item in data["contrasts"]:
        yield item["name"], item["source"], item["distorted"], item["correct"]
    omission = data["omission"]
    yield "сокращение", omission["source"], omission["short"], None
    yield "пропущенный факт", omission["short"], omission["missing"], None


def score_pair(model, tokenizer, source, hypothesis):
    inputs = tokenizer(source, text_pair=hypothesis, truncation=False, return_tensors="pt")
    limit = min(tokenizer.model_max_length, model.config.max_position_embeddings)
    if inputs["input_ids"].shape[1] > limit:
        raise ValueError(f"Пара превышает лимит {limit} токенов")
    logits = model(**inputs).logits
    score = logits.softmax(dim=-1)[0, model.config.label2id["entailment"]].item()
    if not math.isfinite(score):
        raise ValueError("Некорректная оценка entailment")
    return score


def load_model():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    options = dict(revision=CATEGORY_REVISION, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(CATEGORY_MODEL, **options)
    model = AutoModelForSequenceClassification.from_pretrained(
        CATEGORY_MODEL, use_safetensors=True, **options
    ).cpu().eval()
    if set(model.config.label2id) != {"entailment", "not_entailment"}:
        raise ValueError(f"Неожиданные метки BGE-M3: {model.config.label2id}")
    return model, tokenizer


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probes", action="store_true", required=True, help="Оценить искусственные пары")
    parser.parse_args()
    cases = list(probes())

    print(f"{CATEGORY_MODEL} {CATEGORY_REVISION} | CPU | 1 поток | батч 1")
    started = perf_counter()
    model, tokenizer = load_model()
    print(f"Загрузка модели и токенизатора: {perf_counter() - started:.3f} с")

    deltas = []
    elapsed = 0.0
    print("Случай | гипотеза | корректный вариант | разность | время случая, мс")
    with torch.inference_mode():
        for name, source, hypothesis, control in cases:
            started = perf_counter()
            score = score_pair(model, tokenizer, source, hypothesis)
            comparison = "— | —"
            if control is not None:
                correct = score_pair(model, tokenizer, source, control)
                deltas.append(correct - score)
                comparison = f"{correct:.8f} | {correct - score:+.8f}"
            duration = perf_counter() - started
            elapsed += duration
            print(f"{name} | {score:.8f} | {comparison} | {duration * 1000:.1f}", flush=True)

    pairs = len(cases) + len(deltas)
    print(f"Корректный вариант выше: {sum(d > 0 for d in deltas)}/{len(deltas)}"
          f" | равенство: {deltas.count(0.0)} | ниже: {sum(d < 0 for d in deltas)}")
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    mib = rss / (1024 ** 2 if sys.platform == "darwin" else 1024)
    print(f"{pairs} пар за {elapsed:.3f} с | среднее {1000 * elapsed / pairs:.1f} мс/пара"
          f" | пик RSS процесса {mib:.1f} МиБ")


if __name__ == "__main__":
    main()
