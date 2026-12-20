"""Compare saved category and sentiment predictions against the same documents."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent


def evaluate(task, path, expected, labels):
    results = json.loads(path.read_text(encoding="utf-8"))["results"]
    if results.keys() != expected.keys():
        raise ValueError(f"Document names differ from expected.json in {path}")

    counts = Counter()
    correct = set()
    for name, truth in expected.items():
        prediction = results[name].get(task)
        if prediction not in labels or truth[task] not in labels:
            raise ValueError(f"Missing or unknown {task} for {name} in {path} or expected.json")
        counts[truth[task], prediction] += 1
        if truth[task] == prediction:
            correct.add(name)

    print(task, path.name)
    print("expected/predicted", *labels, sep="\t")
    scores = []
    for label in labels:
        row = [counts[label, other] for other in labels]
        print(label, *row, sep="\t")
        predicted = sum(counts[other, label] for other in labels)
        denominator = sum(row) + predicted
        scores.append(2 * counts[label, label] / denominator if denominator else 0.0)
    accuracy = len(correct) / len(expected)
    print(f"Accuracy {len(correct)}/{len(expected)} ({accuracy:.1%}), macro F1 {mean(scores):.3f}")
    return correct


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("category", type=Path)
    parser.add_argument("sentiment", type=Path)
    parser.add_argument("--expected", type=Path, default=HERE / "expected.json")
    args = parser.parse_args()
    expected = json.loads(args.expected.read_text(encoding="utf-8"))
    # Keep the row and column order of the original E2 matrices.
    reference = json.loads((HERE / "e2.json").read_text(encoding="utf-8"))
    category = evaluate("category", args.category, expected, list(reference["category_hypotheses"]))
    sentiment = evaluate("sentiment", args.sentiment, expected, list(reference["sentiment_hypotheses"]))
    print(f"Both correct {len(category & sentiment)}/{len(expected)}")
