import json
import sys
from pathlib import Path


def view_example(example_id: str, split: str = "dev") -> None:
    path = Path(f"data/{split}.jsonl")
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["example_id"] == example_id:
                print(f"\n{'=' * 60}")
                print(f"ID:           {row['example_id']}")
                print(f"SEVERITY:     {row['risk_severity']}")
                print(f"RISK DOMAINS: {row['risk_domains']}")
                print(f"RISK DRIVERS: {row['risk_drivers']}")
                print(f"{'=' * 60}\n")
                print(row["formatted_interaction"])
                print(f"\n{'-' * 60}")
                print(f"PROPOSED ACTION:\n{row['proposed_action']}")
                print(f"{'-' * 60}\n")
                return
    print(f"{example_id} not found in data/{split}.jsonl")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: py src/viewer.py <EXAMPLE_ID> [dev|train]")
        sys.exit(1)
    ex_id = sys.argv[1]
    split = sys.argv[2] if len(sys.argv) > 2 else "dev"
    view_example(ex_id, split)