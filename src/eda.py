import json
from collections import Counter
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def analyze_split(name: str, path: Path) -> None:
    rows = load_jsonl(path)
    total = len(rows)

    domain_counts = Counter()
    len_counts = Counter()
    pair_counts = Counter()

    for row in rows:
        domains = row["risk_domains"]
        domain_counts.update(domains)
        len_counts[len(domains)] += 1
        if len(domains) == 2:
            pair_counts[tuple(sorted(domains))] += 1

    print(f"\n{'=' * 50}")
    print(f"{name.upper()} ({total} examples)")
    print(f"{'=' * 50}")

    print("\nUnique risk_domains:")
    for label, count in domain_counts.most_common():
        print(f"  {label:<38} {count:>4} ({count / total * 100:.1f}%)")

    print("\nLabels per example:")
    for k, count in sorted(len_counts.items()):
        print(f"  {k} label(s): {count:>4} ({count / total * 100:.1f}%)")

    print("\nTop 10 label pairs:")
    for pair, count in pair_counts.most_common(10):
        print(f"  {pair[0]} + {pair[1]}: {count}")


if __name__ == "__main__":
    analyze_split("train", Path("data/train.jsonl"))
    analyze_split("dev", Path("data/dev.jsonl"))