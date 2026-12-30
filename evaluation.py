"""Deterministic, dependency-free lexical evaluation for summary experiments."""

from collections import Counter
import argparse
import json
import random
import re
from pathlib import Path
from statistics import mean

METRICS = ("rouge1", "rouge2", "rougeL")


def tokenize(text):
    if not isinstance(text, str):
        raise TypeError("Summaries must be strings.")
    return re.findall(r"\w+", text.casefold(), flags=re.UNICODE)


def f1(overlap, predicted_count, reference_count):
    return 2 * overlap / (predicted_count + reference_count) if predicted_count and reference_count else 0.0


def ngram_counts(tokens, n):
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def rouge_n(prediction, reference, n):
    p = ngram_counts(prediction, n)
    r = ngram_counts(reference, n)
    return f1(sum((p & r).values()), sum(p.values()), sum(r.values()))


def lcs_length(left, right):
    # Dynamic programming with linear space in the shorter sequence.
    if len(right) > len(left):
        left, right = right, left
    previous = [0] * (len(right) + 1)
    for a in left:
        current = [0]
        for j, b in enumerate(right, 1):
            current.append(previous[j - 1] + 1 if a == b else max(current[-1], previous[j]))
        previous = current
    return previous[-1]


def score(prediction, reference):
    p, r = tokenize(prediction), tokenize(reference)
    return {
        "rouge1": rouge_n(p, r, 1),
        "rouge2": rouge_n(p, r, 2),
        "rougeL": f1(lcs_length(p, r), len(p), len(r)),
    }


def validate_rows(rows):
    if not isinstance(rows, list) or not rows:
        raise ValueError("Input must be a non-empty list of evaluation records.")
    if not isinstance(rows[0], dict) or not isinstance(rows[0].get("predictions"), dict):
        raise ValueError("Each record must contain a predictions object.")
    methods = sorted(rows[0]["predictions"])
    if not methods:
        raise ValueError("At least one prediction method is required.")
    ids = set()
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str):
            raise ValueError("Each row must have a string ID.")
        if row["id"] in ids:
            raise ValueError("Duplicate evaluation ID: " + row["id"])
        ids.add(row["id"])
        if not isinstance(row.get("reference"), str):
            raise ValueError("Each reference must be text.")
        if not isinstance(row.get("predictions"), dict) or sorted(row["predictions"]) != methods:
            raise ValueError("All methods must predict every evaluation example.")
        if any(not isinstance(v, str) for v in row["predictions"].values()):
            raise ValueError("Predictions must be text.")
    return methods


def bootstrap_delta(values, seed=42, iterations=1000):
    """Paired percentile bootstrap of the mean difference; no independence claim."""
    if iterations < 1 or not values:
        raise ValueError("Bootstrap requires examples and a positive iteration count.")
    rng = random.Random(seed)
    draws = sorted(mean(rng.choices(values, k=len(values))) for _ in range(iterations))
    last = len(draws) - 1
    return {
        "mean_delta": mean(values),
        "ci95_low": draws[int(.025 * last)],
        "ci95_high": draws[int(.975 * last)],
    }


def evaluate(rows, seed=42, bootstrap_iterations=1000):
    methods = validate_rows(rows)
    scores = {}
    for name in methods:
        scores[name] = [score(row["predictions"][name], row["reference"]) for row in rows]
    result = {
        "scoring": "Whitespace-independent word tokens; casefolded, no stemming; macro-average F1",
        "examples": len(rows),
        "methods": {
            method: {metric: mean(s[metric] for s in scores[method]) for metric in METRICS}
            for method in methods
        },
        "paired_rougeL_deltas": {},
    }
    if "baseline" in methods:
        for name in methods:
            if name == "baseline":
                continue
            values = [a["rougeL"] - b["rougeL"] for a, b in zip(scores[name], scores["baseline"])]
            result["paired_rougeL_deltas"][name + " vs baseline"] = bootstrap_delta(
                values, seed, bootstrap_iterations
            )
    return result


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def markdown_report(report):
    lines = [
        "# Summary evaluation", "",
        f"Examples: **{report['examples']}**", "",
        "| Method | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 |",
        "|---|---:|---:|---:|",
    ]
    for name, scores in report["methods"].items():
        safe_name = name.replace("|", "&#124;").replace("\n", " ")
        values = " | ".join(f"{scores[m]:.4f}" for m in METRICS)
        lines.append(f"| {safe_name} | {values} |")
    lines.extend(["", "Scores measure lexical overlap, not factual accuracy."])
    if report["paired_rougeL_deltas"]:
        lines.extend(["", "## Paired ROUGE-L differences vs. baseline", "",
                      "| Comparison | Mean delta | 95% bootstrap interval |",
                      "|---|---:|---:|"])
        for key, d in report["paired_rougeL_deltas"].items():
            safe_key = key.replace("|", "&#124;").replace("\n", " ")
            lines.append(f"| {safe_key} | {d['mean_delta']:+.4f} | [{d['ci95_low']:+.4f}, {d['ci95_high']:+.4f}] |")
        lines.extend(["", "Intervals are descriptive; tiny samples are not reliable evidence of generalization."])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Directory for JSON and Markdown")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rows = json.loads(args.input.read_text(encoding="utf-8"))
    result = evaluate(rows, seed=args.seed)
    save_json(args.output / "metrics.json", result)
    (args.output / "report.md").write_text(markdown_report(result), encoding="utf-8")
    print(markdown_report(result))


if __name__ == "__main__":
    main()
