"""Score a JSONL file or submission ZIP locally using the server's exact metrics."""
import argparse
import json
import tempfile
import zipfile
from pathlib import Path
from metrics import read_jsonl, score_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("submission")
    parser.add_argument("--gold", default="data/dev_labels.jsonl")
    parser.add_argument("--task", choices=["1", "2a", "2b", "all"], default="all")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temporary:
        path = Path(args.submission)
        if zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as archive:
                matches = [i for i in archive.infolist() if i.filename == "predictions.jsonl"]
                if len(matches) != 1 or matches[0].file_size > 50 * 1024 * 1024:
                    raise ValueError("ZIP must have exactly one root predictions.jsonl, at most 50 MiB")
                path = Path(temporary) / "predictions.jsonl"
                path.write_bytes(archive.read(matches[0]))
        gold, predictions = read_jsonl(args.gold), read_jsonl(path)
        report = {}
        for task in (["1", "2a", "2b"] if args.task == "all" else [args.task]):
            primary, diagnostics = score_rows(gold, predictions, task)
            report[task] = {"primary": primary, "diagnostics": diagnostics}
        print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
