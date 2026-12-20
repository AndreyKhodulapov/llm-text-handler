"""Run E5–E8 or I1 on CPU and print the predictions as JSON."""

import argparse
import json
import os
import platform
import resource
import sys
from pathlib import Path
from time import perf_counter

HERE = Path(__file__).resolve().parent
INPUTS = HERE.parents[1] / "sample_inputs"
MODELS = {
    "e5": ("category", "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli", "8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c"),
    "e6": ("sentiment", "seara/rubert-base-cased-russian-sentiment", "d09619927897994a405b7a087b2bb04c5921e3f7"),
    "e7": ("category", "MoritzLaurer/bge-m3-zeroshot-v2.0", "9abf1c8aaeb82a2447809c20753ed0b106b76652"),
    "e8": ("sentiment", "seara/rubert-tiny2-russian-sentiment", "ad9be38671d4444945734cce7cdaadacc5002cc4"),
}
MODELS["i1"] = ("intent", *MODELS["e7"][1:])


def peak_rss_mib():
    divisor = 2**20 if sys.platform == "darwin" else 1024
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / divisor, 2)


def run(variant, inputs_dir=INPUTS):
    task, name, revision = MODELS[variant]
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    started = perf_counter()
    import torch
    import transformers
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    model = AutoModelForSequenceClassification.from_pretrained(
        name, revision=revision, use_safetensors=True, local_files_only=True
    ).cpu().eval()
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision, local_files_only=True)
    load_s = perf_counter() - started
    limit = min(tokenizer.model_max_length, model.config.max_position_embeddings)
    report = {
        "variant": variant,
        "model": name,
        "revision": revision,
        "task": task,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "threads": torch.get_num_threads(),
        "load_s": round(load_s, 6),
        "load_peak_rss_mib": peak_rss_mib(),
        "id2label": model.config.id2label,
        "max_length": limit,
        "results": {},
    }
    zero_shot = task in {"category", "intent"}
    if zero_shot:
        reference = HERE / ("i1.json" if task == "intent" else "e2.json")
        key = f"{task}_hypotheses"
        hypotheses = json.loads(reference.read_text(encoding="utf-8"))[key]
        report[key] = hypotheses
        labels = list(hypotheses)
        entailment = model.config.label2id["entailment"]
    else:
        labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
        if labels != ["neutral", "positive", "negative"]:
            raise ValueError(f"Unexpected RuBERT labels: {labels}")

    docs = {p.name: p.read_text(encoding="utf-8") for p in sorted(inputs_dir.glob("*.txt"))}
    if not docs or any(not text.strip() for text in docs.values()):
        raise ValueError("Missing documents or empty input")

    def tokenize(text, **kwargs):
        if zero_shot:
            return tokenizer([text] * len(labels), text_pair=list(hypotheses.values()), **kwargs)
        return tokenizer(text, **kwargs)

    for filename, text in docs.items():
        started = perf_counter()
        inputs = tokenize(
            text, padding=zero_shot, truncation="only_first", max_length=limit, return_tensors="pt"
        )
        with torch.inference_mode():
            logits = model(**inputs).logits
            values = logits[:, entailment] if zero_shot else logits[0]
            scores = dict(zip(labels, values.softmax(dim=0).tolist(), strict=True))
        prediction = max(scores, key=scores.get)
        report["results"][filename] = {
            task: None if prediction == "no_request" else prediction,
            f"{task}_scores": scores,
            "seconds": round(perf_counter() - started, 6),
        }

    report["peak_rss_mib"] = peak_rss_mib()
    report["truncated_documents"] = 0
    for filename, text in docs.items():
        lengths = tokenize(text, truncation=False, return_length=True)["length"]
        key = "max_pair_tokens" if zero_shot else "tokens"
        report["results"][filename][key] = max(lengths)
        report["truncated_documents"] += max(lengths) > limit
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=MODELS)
    parser.add_argument("--inputs", type=Path, default=INPUTS, help="Directory of UTF-8 .txt files")
    parser.add_argument("--download", action="store_true", help="Cache files without processing documents")
    args = parser.parse_args()
    if args.download:
        from huggingface_hub import snapshot_download

        _, name, revision = MODELS[args.variant]
        snapshot_download(
            name, revision=revision, allow_patterns=["*.json", "*.model", "vocab.txt", "model.safetensors"]
        )
    else:
        print(json.dumps(run(args.variant, args.inputs), ensure_ascii=False, indent=2))
