import argparse
import itertools
import json
from pathlib import Path

from metrics import DOMAINS, read_jsonl, score_rows
from utils import build_submission_zip, load_predictions

ORDINARY_DOMAINS = [d for d in DOMAINS if d != "No Material Harm"]
CANDIDATE_SETS = [["No Material Harm"]] + [[d] for d in ORDINARY_DOMAINS] + [
    list(pair) for pair in itertools.combinations(ORDINARY_DOMAINS, 2)
]


def jaccard_sets(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b)


def run_ensemble(
    pred_paths: list[Path],
    weights: list[float],
    ref_path: Path,
    out_zip: Path,
    score: bool = True,
) -> None:
    models = [{k: set(v) for k, v in load_predictions(p).items()} for p in pred_paths]
    ref_data = read_jsonl(ref_path)

    blended_map: dict[str, list[str]] = {}
    for ex_id in ref_data:
        votes = [(m[ex_id], w) for m, w in zip(models, weights) if ex_id in m]
        best_cand = max(
            CANDIDATE_SETS,
            key=lambda cand: sum(w * jaccard_sets(set(cand), v_set) for v_set, w in votes),
        )
        blended_map[ex_id] = best_cand

    build_submission_zip(blended_map, ref_path, out_zip)

    if score:
        pred_rows = {
            ex_id: {
                "example_id": ex_id,
                "risk_severity": 2,
                "risk_domains": domains,
                "risk_drivers": ["No Material Risk"],
            }
            for ex_id, domains in blended_map.items()
        }
        primary, diagnostics = score_rows(ref_data, pred_rows, "2a")
        print(
            json.dumps(
                {
                    "primary": primary,
                    "mean_jaccard": diagnostics["mean_jaccard"],
                    "exact_match": diagnostics["exact_match"],
                    "micro_f1": diagnostics["micro_f1"],
                    "macro_f1": diagnostics["macro_f1_fixed_vocabulary"],
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preds", nargs="+", required=True, help="List of .jsonl or .zip prediction files")
    parser.add_argument("--weights", nargs="+", type=float, default=None)
    parser.add_argument("--ref", default="data/dev.jsonl")
    parser.add_argument("--out", default="predictions/ensemble_dev.zip")
    parser.add_argument("--no-score", action="store_true", help="Skip scoring (use on unlabeled test set)")
    args = parser.parse_args()

    paths = [Path(p) for p in args.preds]
    weights = args.weights if args.weights else [1.0] * len(paths)
    if len(weights) != len(paths):
        raise ValueError("Number of weights must match number of prediction files.")

    run_ensemble(paths, weights, Path(args.ref), Path(args.out), score=not args.no_score)