import json
import sys
from pathlib import Path


def load_by_id(path: Path) -> dict[str, list[str]]:
    data = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                data[row["example_id"]] = row["risk_domains"]
    return data


def jaccard(pred: list[str], gold: list[str]) -> float:
    p, g = set(pred), set(gold)
    if not p and not g:
        return 1.0
    if not p or not g:
        return 0.0
    return len(p & g) / len(p | g)


def evaluate(gold_path: Path, pred_path: Path, show_errors: int = 10) -> float:
    gold = load_by_id(gold_path)
    pred = load_by_id(pred_path)

    scores = []
    errors = []

    for ex_id, pred_labels in pred.items():
        if ex_id not in gold:
            print(f"Warning: {ex_id} not found in gold file.")
            continue
        gold_labels = gold[ex_id]
        score = jaccard(pred_labels, gold_labels)
        scores.append(score)
        if score < 1.0:
            errors.append((score, ex_id, pred_labels, gold_labels))

    mean_score = sum(scores) / len(scores) if scores else 0.0
    print(f"Evaluated:    {len(scores)} examples")
    print(f"Mean Jaccard: {mean_score:.4f}")
    print(f"Exact match:  {sum(s == 1.0 for s in scores)} / {len(scores)}")

    if errors and show_errors > 0:
        print(f"\nSample mistakes (showing {min(show_errors, len(errors))} of {len(errors)}):")
        for score, ex_id, p, g in errors[:show_errors]:
            print(f"  {ex_id} (J={score:.2f}) | Pred: {p} | Gold: {g}")

    return mean_score


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python src/metrics.py <gold.jsonl> <pred.jsonl>")
        sys.exit(1)
    evaluate(Path(sys.argv[1]), Path(sys.argv[2]))