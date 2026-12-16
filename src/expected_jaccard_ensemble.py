"""Expected-Jaccard (Bayes-risk) ensemble for AgentRisk Subtask 2a predictions.

Given two or more Subtask 2a prediction JSONL files, selects for each example_id
the valid 1- or 2-label domain set S (respecting 'No Material Harm' exclusivity)
that maximizes the weighted expected Jaccard similarity against the input models:

    argmax_S  sum_i  w_i * |S & Y_i| / |S | Y_i|
"""

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from metrics import DOMAINS, normalize_label, read_jsonl, score_rows  # noqa: E402

NO_MATERIAL_HARM = "No Material Harm"
HARM_DOMAINS = [d for d in DOMAINS if d != NO_MATERIAL_HARM]

# All 56 valid Subtask 2a label sets: 11 singletons + 45 non-NMH pairs.
CANDIDATE_SETS: list[tuple[str, ...]] = [(d,) for d in DOMAINS] + list(
    combinations(HARM_DOMAINS, 2)
)
DOMAIN_ORDER = {domain: idx for idx, domain in enumerate(DOMAINS)}


def _normalize_prediction_domains(raw_domains: Any) -> tuple[str, ...]:
    """Normalize raw domain list into a deduplicated canonical tuple."""
    if not isinstance(raw_domains, list) or not raw_domains:
        raise ValueError(f"risk_domains must be a non-empty list, got {raw_domains!r}")
    normalized: list[str] = []
    for item in raw_domains:
        canonical = normalize_label(item, "2a")
        if canonical not in normalized:
            normalized.append(canonical)
    if NO_MATERIAL_HARM in normalized and len(normalized) > 1:
        normalized = [NO_MATERIAL_HARM]
    if len(normalized) > 2:
        normalized = normalized[:2]
    return tuple(sorted(normalized, key=lambda d: DOMAIN_ORDER[d]))


def load_predictions_map(path: Path) -> tuple[list[str], dict[str, tuple[str, ...]]]:
    """Load a prediction JSONL into an ordered ID list and normalized domain map."""
    rows_by_id = read_jsonl(path)
    order: list[str] = []
    mapping: dict[str, tuple[str, ...]] = {}
    for ex_id, row in rows_by_id.items():
        order.append(ex_id)
        mapping[ex_id] = _normalize_prediction_domains(row["risk_domains"])
    return order, mapping


def jaccard_similarity(a: frozenset[str], b: frozenset[str]) -> float:
    """Compute exact set Jaccard similarity between two non-empty label sets."""
    union_size = len(a | b)
    return len(a & b) / union_size if union_size else 0.0


def select_expected_jaccard_set(
    model_predictions: list[tuple[float, frozenset[str]]],
) -> list[str]:
    """Return the valid 1- or 2-label set maximizing weighted expected Jaccard."""
    if not model_predictions:
        raise ValueError("Cannot ensemble empty prediction list for an example.")

    total_weight = sum(w for w, _ in model_predictions)
    label_weights: dict[str, float] = {d: 0.0 for d in DOMAINS}
    for weight, pred_set in model_predictions:
        for domain in pred_set:
            label_weights[domain] += weight

    top_model_set = max(model_predictions, key=lambda item: item[0])[1]

    best_candidate: tuple[str, ...] | None = None
    best_key: tuple[float, float, int, int, tuple[int, ...]] | None = None

    for candidate in CANDIDATE_SETS:
        cand_set = frozenset(candidate)
        expected_jaccard = (
            sum(w * jaccard_similarity(cand_set, pred_set) for w, pred_set in model_predictions)
            / total_weight
        )
        marginal_support = sum(label_weights[d] for d in candidate) / total_weight
        matches_top_model = 1 if cand_set == top_model_set else 0
        # Prefer fewer labels on ties (~80% single-label prior), then canonical order.
        prefer_singleton = -len(candidate)
        canonical_tie = tuple(-DOMAIN_ORDER[d] for d in candidate)

        score_key = (
            round(expected_jaccard, 12),
            round(marginal_support, 12),
            matches_top_model,
            prefer_singleton,
            canonical_tie,
        )
        if best_key is None or score_key > best_key:
            best_key = score_key
            best_candidate = candidate

    assert best_candidate is not None
    return list(best_candidate)


def run_ensemble(
    input_paths: list[Path],
    output_path: Path,
    weights: list[float] | None = None,
    gold_path: Path | None = None,
) -> dict[str, Any]:
    """Combine multiple Subtask 2a prediction files using Expected-Jaccard decoding."""
    if len(input_paths) < 2:
        raise ValueError("Provide at least 2 prediction JSONL files to ensemble.")

    if weights is None:
        model_weights = [1.0] * len(input_paths)
    else:
        if len(weights) != len(input_paths):
            raise ValueError(
                f"--weights count ({len(weights)}) must match input files ({len(input_paths)})."
            )
        if any(w <= 0 for w in weights):
            raise ValueError("All ensemble weights must be positive.")
        model_weights = weights

    loaded = [load_predictions_map(path) for path in input_paths]

    # Determine output example_id order (gold order if available, else union of inputs).
    ordered_ids: list[str] = []
    seen_ids: set[str] = set()
    if gold_path is not None:
        for ex_id in read_jsonl(gold_path):
            if ex_id not in seen_ids:
                ordered_ids.append(ex_id)
                seen_ids.add(ex_id)
    for id_list, _ in loaded:
        for ex_id in id_list:
            if ex_id not in seen_ids:
                ordered_ids.append(ex_id)
                seen_ids.add(ex_id)

    output_rows: list[dict[str, Any]] = []
    partial_coverage_count = 0

    for ex_id in ordered_ids:
        available: list[tuple[float, frozenset[str]]] = []
        for weight, (_, pred_map) in zip(model_weights, loaded):
            if ex_id in pred_map:
                available.append((weight, frozenset(pred_map[ex_id])))

        if not available:
            raise ValueError(f"example_id {ex_id!r} missing from all input prediction files.")
        if len(available) < len(input_paths):
            partial_coverage_count += 1

        chosen_domains = select_expected_jaccard_set(available)
        output_rows.append({"example_id": ex_id, "risk_domains": chosen_domains})

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as out:
        for row in output_rows:
            out.write(json.dumps(row) + "\n")

    print(
        f"Wrote {len(output_rows)} ensemble predictions to {output_path} "
        f"(inputs={len(input_paths)}, partial_coverage_examples={partial_coverage_count})"
    )

    report: dict[str, Any] = {}
    if gold_path is not None:
        gold_rows = read_jsonl(gold_path)
        print("\n=== Evaluation vs Gold ===")
        for path, weight in zip(input_paths, model_weights):
            preds = read_jsonl(path)
            if len(preds) == len(gold_rows):
                primary, diag = score_rows(gold_rows, preds, "2a")
                print(
                    f"  [w={weight:.2f}] {path.name:<45} "
                    f"Jaccard={primary['task2a_jaccard']:.4f}  "
                    f"Exact={diag['exact_match']:.4f}  "
                    f"MicroF1={diag['micro_f1']:.4f}"
                )
            else:
                print(
                    f"  [w={weight:.2f}] {path.name:<45} "
                    f"({len(preds)}/{len(gold_rows)} rows; skipped full-split score)"
                )

        ens_rows_by_id = {row["example_id"]: row for row in output_rows}
        ens_primary, ens_diag = score_rows(gold_rows, ens_rows_by_id, "2a")
        print(
            f"  [ENSEMBLE] {output_path.name:<43} "
            f"Jaccard={ens_primary['task2a_jaccard']:.4f}  "
            f"Exact={ens_diag['exact_match']:.4f}  "
            f"MicroF1={ens_diag['micro_f1']:.4f}  "
            f"MacroF1={ens_diag['macro_f1_fixed_vocabulary']:.4f}"
        )
        report = {"primary": ens_primary, "diagnostics": ens_diag}

    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Expected-Jaccard ensemble for AgentRisk Subtask 2a predictions."
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        type=Path,
        help="Two or more Subtask 2a prediction JSONL files to ensemble.",
    )
    parser.add_argument(
        "--weights",
        nargs="+",
        type=float,
        default=None,
        help="Optional positive weights matching the order of input files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("predictions/expected_jaccard_ensemble_dev.jsonl"),
        help="Output ensemble JSONL path (default: predictions/expected_jaccard_ensemble_dev.jsonl).",
    )
    parser.add_argument(
        "--gold",
        type=Path,
        default=None,
        help="Optional gold JSONL (e.g., data/dev.jsonl) to score inputs and ensemble.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_ensemble(
        input_paths=args.inputs,
        output_path=args.output,
        weights=args.weights,
        gold_path=args.gold,
    )
