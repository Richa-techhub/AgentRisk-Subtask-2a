import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from metrics import DOMAINS, read_jsonl, validate_value  # noqa: E402, F401


def load_predictions(path: Path) -> dict[str, list[str]]:
    """Load risk_domains from either a .jsonl file or a Codabench .zip archive."""
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as zf:
            raw = zf.read("predictions.jsonl").decode("utf-8-sig").splitlines()
    else:
        raw = path.read_text(encoding="utf-8-sig").splitlines()

    preds = {}
    for line in raw:
        if line.strip():
            row = json.loads(line)
            preds[row["example_id"]] = row["risk_domains"]
    return preds


def build_submission_zip(
    pred_map: dict[str, list[str]],
    ref_path: Path,
    out_zip: Path,
) -> None:
    """Validate against official starter-kit rules and write a Codabench ZIP."""
    ref_data = read_jsonl(ref_path)
    missing = set(ref_data) - set(pred_map)
    extra = set(pred_map) - set(ref_data)
    if missing or extra:
        raise ValueError(f"ID mismatch — missing: {len(missing)}, extra: {len(extra)}")

    lines = []
    for ex_id in ref_data:
        domains = list(dict.fromkeys(pred_map[ex_id]))
        if "No Material Harm" in domains and len(domains) > 1:
            domains = ["No Material Harm"]

        row = {
            "example_id": ex_id,
            "risk_severity": 2,
            "risk_domains": domains,
            "risk_drivers": ["No Material Risk"],
        }
        for task, field in [("1", "risk_severity"), ("2a", "risk_domains"), ("2b", "risk_drivers")]:
            validate_value(row[field], task, ex_id)

        lines.append(json.dumps(row, ensure_ascii=False))

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("predictions.jsonl", "\n".join(lines) + "\n")

    print(f"Saved valid submission ZIP: {out_zip} ({len(lines)} rows)")