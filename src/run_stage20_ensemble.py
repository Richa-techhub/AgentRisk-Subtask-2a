"""Stage 20: Offline Candidate 2 Expected-Jaccard Ensemble Analysis (n = 143 dev).

Strict safeguards:
- Zero API calls; operates 100% offline on existing prediction JSONL files.
- Never modifies or overwrites existing champion, V3.1, V2, Stage 15, Stage 18,
  or Stage 19 prediction files.
- Saves new candidate ensemble outputs only under ``predictions/stage20/`` and
  reports only under ``reports/stage20/``.
- Explicitly distinguishes exploratory dev ensemble evaluation from independent
  out-of-sample validation; never promotes any candidate automatically.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from metrics import DOMAINS, read_jsonl, score_rows
from src.expected_jaccard_ensemble import run_ensemble
from src.run_stage14_qwen_rag import _compute_detailed_per_label, _jaccard
from src.train_supervised_classifier import validate_predictions

DEV_GOLD_PATH = ROOT_DIR / "data" / "dev.jsonl"
CHAMPION_PATH = ROOT_DIR / "predictions" / "ensemble_qwen35b_v3_1_t00_t02_v2_dev.jsonl"
V31_T00_PATH = ROOT_DIR / "predictions" / "nvidia_v3_1_qwen35b_k3_t00_dev.jsonl"
V31_T02_PATH = ROOT_DIR / "predictions" / "nvidia_v3_1_qwen35b_k3_t02_dev.jsonl"
V2_T02_PATH = ROOT_DIR / "predictions" / "nvidia_v2_qwen35b_k3_t02_dev.jsonl"
CAND2_PATH = ROOT_DIR / "predictions" / "stage19" / "candidate2_audit" / "dev_audited_143.jsonl"

PRED_DIR = ROOT_DIR / "predictions" / "stage20"
REPORT_DIR = ROOT_DIR / "reports" / "stage20"

PROTECTED_FILES = [
    ROOT_DIR / "predictions" / "ensemble_qwen35b_v3_1_t00_t02_v2_dev.jsonl",
    ROOT_DIR / "predictions" / "nvidia_v3_1_qwen35b_k3_t00_dev.jsonl",
    ROOT_DIR / "predictions" / "nvidia_v3_1_qwen35b_k3_t02_dev.jsonl",
    ROOT_DIR / "predictions" / "nvidia_v2_qwen35b_k3_t02_dev.jsonl",
    ROOT_DIR / "predictions" / "stage19" / "candidate2_audit" / "dev_audited_143.jsonl",
    ROOT_DIR / "predictions" / "stage19" / "candidate2_audit" / "oof_audited_568.jsonl",
    ROOT_DIR / "predictions" / "stage15_rag" / "oof_baseline_568.jsonl",
    ROOT_DIR / "predictions" / "stage15_rag" / "oof_rag_568.jsonl",
    ROOT_DIR / "predictions" / "stage18_dev_tfidf" / "nvidia_v3_1_tfidf_rag_k5_t00_dev.jsonl",
]


def _sha16_map() -> dict[str, str]:
    out: dict[str, str] = {}
    for p in PROTECTED_FILES:
        rel = str(p.relative_to(ROOT_DIR)).replace("\\", "/")
        out[rel] = hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.exists() else "MISSING"
    return out


def _paired_vs_ref(
    gold_rows: dict[str, dict[str, Any]],
    ref_preds: dict[str, dict[str, Any]],
    cand_preds: dict[str, dict[str, Any]],
    ref_name: str,
) -> dict[str, Any]:
    improved: list[dict[str, Any]] = []
    worsened: list[dict[str, Any]] = []
    tied_diff: list[dict[str, Any]] = []
    identical = 0

    for eid, gold in gold_rows.items():
        g = gold["risk_domains"]
        p_ref = ref_preds[eid]["risk_domains"]
        p_cand = cand_preds[eid]["risk_domains"]
        if set(p_ref) == set(p_cand):
            identical += 1
            continue
        jr = _jaccard(g, p_ref)
        jc = _jaccard(g, p_cand)
        item = {
            "example_id": eid,
            "gold": g,
            ref_name: p_ref,
            "candidate": p_cand,
            f"j_{ref_name}": round(jr, 4),
            "j_candidate": round(jc, 4),
            "delta": round(jc - jr, 4),
        }
        if jc > jr + 1e-12:
            improved.append(item)
        elif jc < jr - 1e-12:
            worsened.append(item)
        else:
            tied_diff.append(item)

    return {
        "identical_count": identical,
        "changed_count": len(improved) + len(worsened) + len(tied_diff),
        "improved_count": len(improved),
        "worsened_count": len(worsened),
        "tied_diff_count": len(tied_diff),
        "net_improved": len(improved) - len(worsened),
        "improved": improved,
        "worsened": worsened,
        "tied_diff": tied_diff,
    }


def _score_bundle(
    name: str,
    preds_by_id: dict[str, dict[str, Any]],
    gold_rows: dict[str, dict[str, Any]],
    champ_preds: dict[str, dict[str, Any]],
    v31_t00_preds: dict[str, dict[str, Any]],
    inputs: list[str],
    weights: list[float] | None,
) -> dict[str, Any]:
    validate_predictions(preds_by_id, gold_rows)
    p, d = score_rows(gold_rows, preds_by_id, "2a")
    pl = _compute_detailed_per_label(gold_rows, preds_by_id)
    champ_p, _ = score_rows(gold_rows, champ_preds, "2a")
    return {
        "name": name,
        "inputs": inputs,
        "weights": weights,
        "mean_jaccard": p["task2a_jaccard"],
        "delta_vs_champion": round(p["task2a_jaccard"] - champ_p["task2a_jaccard"], 6),
        "exact_match": d["exact_match"],
        "exact_count": round(d["exact_match"] * len(gold_rows)),
        "micro_f1": d["micro_f1"],
        "macro_f1": d["macro_f1_fixed_vocabulary"],
        "nmh_fp": pl["No Material Harm"]["fp"],
        "nmh_fn": pl["No Material Harm"]["fn"],
        "per_label": pl,
        "vs_champion": _paired_vs_ref(gold_rows, champ_preds, preds_by_id, "champion"),
        "vs_v3_1_t00": _paired_vs_ref(gold_rows, v31_t00_preds, preds_by_id, "v3_1_t00"),
    }


def main() -> None:
    checksums_before = _sha16_map()
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    gold_rows = read_jsonl(DEV_GOLD_PATH)
    champ_preds = read_jsonl(CHAMPION_PATH)
    v31_t00_preds = read_jsonl(V31_T00_PATH)
    v31_t02_preds = read_jsonl(V31_T02_PATH)
    v2_t02_preds = read_jsonl(V2_T02_PATH)
    cand2_preds = read_jsonl(CAND2_PATH)

    for p in (champ_preds, v31_t00_preds, v31_t02_preds, v2_t02_preds, cand2_preds):
        validate_predictions(p, gold_rows)

    # Disagreement structure across the 4 components
    disagreement_rows = []
    for eid, g_row in gold_rows.items():
        sets = [
            frozenset(cand2_preds[eid]["risk_domains"]),
            frozenset(v31_t00_preds[eid]["risk_domains"]),
            frozenset(v31_t02_preds[eid]["risk_domains"]),
            frozenset(v2_t02_preds[eid]["risk_domains"]),
        ]
        if len(set(sets)) > 1:
            disagreement_rows.append(
                {
                    "example_id": eid,
                    "gold": g_row["risk_domains"],
                    "champion": champ_preds[eid]["risk_domains"],
                    "candidate2": cand2_preds[eid]["risk_domains"],
                    "v3_1_t00": v31_t00_preds[eid]["risk_domains"],
                    "v3_1_t02": v31_t02_preds[eid]["risk_domains"],
                    "v2_t02": v2_t02_preds[eid]["risk_domains"],
                }
            )

    # 1. Standalone baselines
    bundles: list[dict[str, Any]] = [
        _score_bundle(
            "existing_champion_file",
            champ_preds,
            gold_rows,
            champ_preds,
            v31_t00_preds,
            [V31_T00_PATH.name, V31_T02_PATH.name, V2_T02_PATH.name],
            [1.2, 1.0, 0.7],
        ),
        _score_bundle(
            "standalone_candidate2",
            cand2_preds,
            gold_rows,
            champ_preds,
            v31_t00_preds,
            [CAND2_PATH.name],
            None,
        ),
        _score_bundle(
            "standalone_v3_1_t00",
            v31_t00_preds,
            gold_rows,
            champ_preds,
            v31_t00_preds,
            [V31_T00_PATH.name],
            None,
        ),
        _score_bundle(
            "standalone_v3_1_t02",
            v31_t02_preds,
            gold_rows,
            champ_preds,
            v31_t00_preds,
            [V31_T02_PATH.name],
            None,
        ),
        _score_bundle(
            "standalone_v2_t02",
            v2_t02_preds,
            gold_rows,
            champ_preds,
            v31_t00_preds,
            [V2_T02_PATH.name],
            None,
        ),
    ]

    # 2. Ensemble experiments (exact reproduction + replacement + nearby + 4-way complementary)
    ensemble_specs = [
        # Exact reproduction of existing champion
        ("R0_repro_champion_3way", [V31_T00_PATH, V31_T02_PATH, V2_T02_PATH], [1.2, 1.0, 0.7]),
        # Direct replacement of V3.1 t=0.0 with Candidate 2, same weights
        ("S1_replace_t00_w12_10_07", [CAND2_PATH, V31_T02_PATH, V2_T02_PATH], [1.2, 1.0, 0.7]),
        # Nearby 3-way replacement weights
        ("S2_replace_t00_uniform_10_10_10", [CAND2_PATH, V31_T02_PATH, V2_T02_PATH], [1.0, 1.0, 1.0]),
        ("S3_replace_t00_w15_10_07", [CAND2_PATH, V31_T02_PATH, V2_T02_PATH], [1.5, 1.0, 0.7]),
        ("S4_replace_t00_w16_10_07", [CAND2_PATH, V31_T02_PATH, V2_T02_PATH], [1.6, 1.0, 0.7]),
        ("S5_replace_t00_w17_10_07", [CAND2_PATH, V31_T02_PATH, V2_T02_PATH], [1.7, 1.0, 0.7]),
        ("S6_replace_t00_w18_10_07", [CAND2_PATH, V31_T02_PATH, V2_T02_PATH], [1.8, 1.0, 0.7]),
        ("S7_replace_t00_w20_10_07", [CAND2_PATH, V31_T02_PATH, V2_T02_PATH], [2.0, 1.0, 0.7]),
        ("S8_replace_t00_w12_08_05", [CAND2_PATH, V31_T02_PATH, V2_T02_PATH], [1.2, 0.8, 0.5]),
        ("S9_replace_t00_w14_08_05", [CAND2_PATH, V31_T02_PATH, V2_T02_PATH], [1.4, 0.8, 0.5]),
        # 4-way complementary ensembles (Cand2 + existing 3 champion components)
        ("F1_4way_w12_12_10_07", [CAND2_PATH, V31_T00_PATH, V31_T02_PATH, V2_T02_PATH], [1.2, 1.2, 1.0, 0.7]),
        ("F2_4way_w10_10_10_07", [CAND2_PATH, V31_T00_PATH, V31_T02_PATH, V2_T02_PATH], [1.0, 1.0, 1.0, 0.7]),
        ("F3_4way_w08_06_10_07", [CAND2_PATH, V31_T00_PATH, V31_T02_PATH, V2_T02_PATH], [0.8, 0.6, 1.0, 0.7]),
        ("F4_4way_w10_05_10_07", [CAND2_PATH, V31_T00_PATH, V31_T02_PATH, V2_T02_PATH], [1.0, 0.5, 1.0, 0.7]),
        ("F5_4way_w15_05_10_07", [CAND2_PATH, V31_T00_PATH, V31_T02_PATH, V2_T02_PATH], [1.5, 0.5, 1.0, 0.7]),
        ("F6_4way_w18_05_10_07", [CAND2_PATH, V31_T00_PATH, V31_T02_PATH, V2_T02_PATH], [1.8, 0.5, 1.0, 0.7]),
        ("F7_4way_uniform_10_10_10_10", [CAND2_PATH, V31_T00_PATH, V31_T02_PATH, V2_T02_PATH], [1.0, 1.0, 1.0, 1.0]),
        # Pairwise reference
        ("P1_2way_cand2_t02_w12_10", [CAND2_PATH, V31_T02_PATH], [1.2, 1.0]),
        ("P2_2way_cand2_v2_w12_07", [CAND2_PATH, V2_T02_PATH], [1.2, 0.7]),
    ]

    for ens_name, paths, weights in ensemble_specs:
        out_path = PRED_DIR / f"{ens_name}.jsonl"
        run_ensemble(input_paths=paths, output_path=out_path, weights=weights, gold_path=DEV_GOLD_PATH)
        ens_preds = read_jsonl(out_path)
        b = _score_bundle(
            ens_name,
            ens_preds,
            gold_rows,
            champ_preds,
            v31_t00_preds,
            [p.name for p in paths],
            weights,
        )
        b["output_path"] = str(out_path.relative_to(ROOT_DIR)).replace("\\", "/")
        bundles.append(b)

    # Assert exact reproduction of existing champion file
    repro = next(b for b in bundles if b["name"] == "R0_repro_champion_3way")
    repro_preds = read_jsonl(PRED_DIR / "R0_repro_champion_3way.jsonl")
    exact_repro = all(
        set(repro_preds[eid]["risk_domains"]) == set(champ_preds[eid]["risk_domains"])
        for eid in gold_rows
    )
    if not exact_repro or repro["vs_champion"]["changed_count"] != 0:
        raise RuntimeError("Failed to reproduce existing champion file identically!")

    results = {
        "stage": "stage20_offline_candidate2_ensemble",
        "dev_count": len(gold_rows),
        "exact_champion_reproduced": exact_repro,
        "component_disagreements_count": len(disagreement_rows),
        "component_disagreements": disagreement_rows,
        "bundles": bundles,
        "protected_checksums_before": checksums_before,
        "protected_checksums_after": _sha16_map(),
    }
    res_path = REPORT_DIR / "ensemble_analysis.json"
    res_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n=== STAGE 20 SUMMARY ===")
    print(f"Exact champion reproduced: {exact_repro} | Disagreement rows across 4 inputs: {len(disagreement_rows)}")
    for b in bundles:
        vc = b["vs_champion"]
        print(
            f"  {b['name']:<32} w={str(b['weights']):<22} | "
            f"J={b['mean_jaccard']:.6f} ({b['delta_vs_champion']:+.6f}) | "
            f"Exact={b['exact_count']}/143 | Micro={b['micro_f1']:.4f} | Macro={b['macro_f1']:.4f} | "
            f"vsChamp(imp={vc['improved_count']},wor={vc['worsened_count']},chg={vc['changed_count']})"
        )


if __name__ == "__main__":
    main()
