"""Stage 21: Offline Champion + Selective Candidate 2 Audit Evaluation (n = 143 dev).

Strict safeguards & isolation contract:
- Zero API calls; operates 100% offline on existing prediction files.
- Never modifies or overwrites any existing predictions, scripts, Stage 19/20
  artifacts, or Champion files.
- Evaluates Candidate 2's frozen label-blind triggers using Champion predictions
  as Pass 1 (after stripping all gold fields from data/dev.jsonl).
- Verifies exact Pass 1 + trigger-reason prompt equivalence before applying any
  existing Stage 19 Pass 2 output from dev_pass2_triggered.jsonl; never
  fabricates missing Pass 2 predictions or tunes trigger rules on gold labels.
- Writes new predictions only under predictions/stage21/ and reports only under
  reports/stage21/. Never promotes any candidate automatically.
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
from src.expected_jaccard_ensemble import NO_MATERIAL_HARM
from src.run_stage14_qwen_rag import (
    _compute_detailed_per_label,
    _jaccard,
    _load_existing_predictions,
)
from src.run_stage19_candidate2 import (
    _build_adjudication_user_prompt,
    _strip_gold,
    evaluate_candidate2_triggers,
)
from src.run_stage19_candidate2_dev import _validate_dev_records
from src.train_supervised_classifier import validate_predictions

DEV_GOLD_PATH = ROOT_DIR / "data" / "dev.jsonl"
CHAMPION_PATH = ROOT_DIR / "predictions" / "ensemble_qwen35b_v3_1_t00_t02_v2_dev.jsonl"
V31_T00_PATH = ROOT_DIR / "predictions" / "nvidia_v3_1_qwen35b_k3_t00_dev.jsonl"
PASS2_TRIGGERED_PATH = (
    ROOT_DIR / "predictions" / "stage19" / "candidate2_audit" / "dev_pass2_triggered.jsonl"
)
CAND2_AUDITED_PATH = (
    ROOT_DIR / "predictions" / "stage19" / "candidate2_audit" / "dev_audited_143.jsonl"
)

PRED_DIR = ROOT_DIR / "predictions" / "stage21"
REPORT_DIR = ROOT_DIR / "reports" / "stage21"

PROTECTED_FILES = [
    ROOT_DIR / "src" / "run_stage19_candidate2.py",
    ROOT_DIR / "src" / "run_stage19_candidate2_dev.py",
    ROOT_DIR / "src" / "run_stage20_ensemble.py",
    ROOT_DIR / "predictions" / "ensemble_qwen35b_v3_1_t00_t02_v2_dev.jsonl",
    ROOT_DIR / "predictions" / "nvidia_v3_1_qwen35b_k3_t00_dev.jsonl",
    ROOT_DIR / "predictions" / "nvidia_v3_1_qwen35b_k3_t02_dev.jsonl",
    ROOT_DIR / "predictions" / "nvidia_v2_qwen35b_k3_t02_dev.jsonl",
    ROOT_DIR / "predictions" / "stage19" / "candidate2_audit" / "dev_pass2_triggered.jsonl",
    ROOT_DIR / "predictions" / "stage19" / "candidate2_audit" / "dev_audited_143.jsonl",
    ROOT_DIR / "predictions" / "stage19" / "candidate2_audit" / "oof_audited_568.jsonl",
    ROOT_DIR / "predictions" / "stage15_rag" / "oof_baseline_568.jsonl",
    ROOT_DIR / "predictions" / "stage15_rag" / "oof_rag_568.jsonl",
    ROOT_DIR / "predictions" / "stage18_dev_tfidf" / "nvidia_v3_1_tfidf_rag_k5_t00_dev.jsonl",
    ROOT_DIR / "reports" / "stage20" / "ensemble_analysis.json",
    ROOT_DIR / "reports" / "stage20" / "ensemble_analysis_report.md",
]


def _sha16_map() -> dict[str, str]:
    out: dict[str, str] = {}
    for p in PROTECTED_FILES:
        rel = str(p.relative_to(ROOT_DIR)).replace("\\", "/")
        out[rel] = hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.exists() else "MISSING"
    return out


def _validate_loaded_map(
    preds: dict[str, dict[str, Any]], expected_ids: list[str], label: str
) -> None:
    valid_domains = set(DOMAINS)
    if set(preds.keys()) != set(expected_ids):
        raise RuntimeError(
            f"{label}: ID mismatch (missing={len(set(expected_ids) - set(preds.keys()))}, "
            f"extra={len(set(preds.keys()) - set(expected_ids))})"
        )
    for eid in expected_ids:
        doms = preds[eid].get("risk_domains")
        if not isinstance(doms, list) or not (1 <= len(doms) <= 2) or len(set(doms)) != len(doms):
            raise RuntimeError(f"{label}: invalid label cardinality on {eid}: {doms!r}")
        if any(d not in valid_domains for d in doms):
            raise RuntimeError(f"{label}: unknown label on {eid}: {doms!r}")
        if NO_MATERIAL_HARM in doms and len(doms) > 1:
            raise RuntimeError(f"{label}: NMH exclusivity violated on {eid}: {doms!r}")


def _score_bundle(
    name: str,
    preds_by_id: dict[str, dict[str, Any]],
    gold_rows: dict[str, dict[str, Any]],
    champ_preds: dict[str, dict[str, Any]],
    trigger_info_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    validate_predictions(preds_by_id, gold_rows)
    p, d = score_rows(gold_rows, preds_by_id, "2a")
    per_label = _compute_detailed_per_label(gold_rows, preds_by_id)
    nmh = per_label[NO_MATERIAL_HARM]

    changed: list[dict[str, Any]] = []
    unchanged = 0
    for eid, g_row in gold_rows.items():
        g = g_row["risk_domains"]
        c_doms = champ_preds[eid]["risk_domains"]
        n_doms = preds_by_id[eid]["risk_domains"]
        if set(c_doms) == set(n_doms):
            unchanged += 1
            continue
        jc = _jaccard(g, c_doms)
        jn = _jaccard(g, n_doms)
        changed.append(
            {
                "example_id": eid,
                "triggers": trigger_info_by_id[eid]["champ_trigger"]["reasons"],
                "champion": c_doms,
                "audited": n_doms,
                "gold": g,
                "j_champion": round(jc, 4),
                "j_audited": round(jn, 4),
                "jaccard_delta": round(jn - jc, 4),
            }
        )

    improved_cnt = sum(1 for c in changed if c["jaccard_delta"] > 1e-12)
    worsened_cnt = sum(1 for c in changed if c["jaccard_delta"] < -1e-12)
    tied_diff_cnt = len(changed) - improved_cnt - worsened_cnt

    return {
        "name": name,
        "mean_jaccard": p["task2a_jaccard"],
        "exact_match": d["exact_match"],
        "exact_count": round(d["exact_match"] * len(gold_rows)),
        "micro_f1": d["micro_f1"],
        "macro_f1": d["macro_f1_fixed_vocabulary"],
        "nmh_fp": nmh["fp"],
        "nmh_fn": nmh["fn"],
        "per_label": per_label,
        "vs_champion": {
            "unchanged_count": unchanged,
            "changed_count": len(changed),
            "improved_count": improved_cnt,
            "worsened_count": worsened_cnt,
            "tied_diff_count": tied_diff_cnt,
            "changed_examples": changed,
        },
    }


def _write_preds(path: Path, dev_ids: list[str], preds: dict[str, dict[str, Any]]) -> dict[str, Any]:
    with path.open("w", encoding="utf-8") as fh:
        for eid in dev_ids:
            fh.write(json.dumps({"example_id": eid, "risk_domains": preds[eid]["risk_domains"]}) + "\n")
    reloaded = _load_existing_predictions(path)
    val = _validate_dev_records(reloaded, dev_ids, path)
    if not val["is_valid_complete"]:
        raise RuntimeError(f"Validation failed for {path}: {val}")
    return val


def main() -> None:
    checksums_before = _sha16_map()

    raw_dev = read_jsonl(DEV_GOLD_PATH)
    dev_ids = list(raw_dev.keys())
    if len(dev_ids) != 143:
        raise RuntimeError(f"Expected 143 dev examples, got {len(dev_ids)}")

    # Strip gold fields immediately so all trigger & eligibility logic stays strictly label-blind
    unlabeled_dev = [_strip_gold(raw_dev[eid]) for eid in dev_ids]

    champ_preds = _load_existing_predictions(CHAMPION_PATH)
    v31_preds = _load_existing_predictions(V31_T00_PATH)
    cand2_preds = _load_existing_predictions(CAND2_AUDITED_PATH)
    pass2_preds = _load_existing_predictions(PASS2_TRIGGERED_PATH)

    _validate_loaded_map(champ_preds, dev_ids, "champion")
    _validate_loaded_map(v31_preds, dev_ids, "v31_t00")
    _validate_loaded_map(cand2_preds, dev_ids, "cand2_audited")

    trigger_audit_by_id: dict[str, dict[str, Any]] = {}
    champ_triggered_ids: list[str] = []
    v31_triggered_ids: list[str] = []
    eligible_pass2_ids: list[str] = []
    missing_pass2_ids: list[str] = []
    prompt_mismatch_ids: list[str] = []
    champ_vs_v31_diffs: list[dict[str, Any]] = []

    for u in unlabeled_dev:
        eid = u["example_id"]
        c_doms = champ_preds[eid]["risk_domains"]
        v_doms = v31_preds[eid]["risk_domains"]

        trig_c = evaluate_candidate2_triggers(u, c_doms)
        trig_v = evaluate_candidate2_triggers(u, v_doms)

        if trig_c["triggered"]:
            champ_triggered_ids.append(eid)
        if trig_v["triggered"]:
            v31_triggered_ids.append(eid)

        p2_exists = eid in pass2_preds
        p2_doms = pass2_preds[eid]["risk_domains"] if p2_exists else None

        prompt_c = (
            _build_adjudication_user_prompt(u, c_doms, trig_c) if trig_c["triggered"] else None
        )
        prompt_v = (
            _build_adjudication_user_prompt(u, v_doms, trig_v) if trig_v["triggered"] else None
        )
        prompt_identical = (prompt_c is not None) and (prompt_c == prompt_v)

        eligible = bool(trig_c["triggered"] and p2_exists and prompt_identical)
        if trig_c["triggered"]:
            if not p2_exists:
                missing_pass2_ids.append(eid)
            elif not prompt_identical:
                prompt_mismatch_ids.append(eid)
            else:
                eligible_pass2_ids.append(eid)

        if set(c_doms) != set(v_doms):
            champ_vs_v31_diffs.append(
                {
                    "example_id": eid,
                    "champion": c_doms,
                    "v31_t00": v_doms,
                    "champ_triggered": trig_c["triggered"],
                    "v31_triggered": trig_v["triggered"],
                }
            )

        trigger_audit_by_id[eid] = {
            "example_id": eid,
            "champ_domains": c_doms,
            "v31_domains": v_doms,
            "champ_trigger": trig_c,
            "v31_trigger": trig_v,
            "pass2_exists": p2_exists,
            "pass2_domains": p2_doms,
            "prompt_identical": prompt_identical,
            "eligible_for_override": eligible,
        }

    # Build purely label-blind selective override variants using ONLY existing Pass 2 results
    variants_spec = [
        (
            "stage21_champ_plus_cand2_all",
            "champion_plus_cand2_pass2_dev.jsonl",
            lambda info: info["eligible_for_override"],
        ),
        (
            "stage21_champ_plus_cand2_t1",
            "champion_plus_cand2_t1_dev.jsonl",
            lambda info: info["eligible_for_override"] and info["champ_trigger"]["t1"],
        ),
        (
            "stage21_champ_plus_cand2_t2",
            "champion_plus_cand2_t2_dev.jsonl",
            lambda info: info["eligible_for_override"] and info["champ_trigger"]["t2"],
        ),
        (
            "stage21_champ_plus_cand2_t3",
            "champion_plus_cand2_t3_dev.jsonl",
            lambda info: info["eligible_for_override"] and info["champ_trigger"]["t3"],
        ),
    ]

    PRED_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # Gold labels are used from here onward ONLY for final evaluation reporting
    champ_bundle = _score_bundle(
        "existing_champion_3way", champ_preds, raw_dev, champ_preds, trigger_audit_by_id
    )
    cand2_bundle = _score_bundle(
        "stage19_cand2_standalone", cand2_preds, raw_dev, champ_preds, trigger_audit_by_id
    )

    variant_bundles: dict[str, dict[str, Any]] = {}
    validations: dict[str, dict[str, Any]] = {}
    for var_name, fname, gate_fn in variants_spec:
        out_preds: dict[str, dict[str, Any]] = {}
        overridden_ids: list[str] = []
        for eid in dev_ids:
            info = trigger_audit_by_id[eid]
            if gate_fn(info):
                doms = list(info["pass2_domains"])
                overridden_ids.append(eid)
            else:
                doms = list(info["champ_domains"])
            out_preds[eid] = {"example_id": eid, "risk_domains": doms}

        val = _write_preds(PRED_DIR / fname, dev_ids, out_preds)
        validations[fname] = val
        bundle = _score_bundle(var_name, out_preds, raw_dev, champ_preds, trigger_audit_by_id)
        bundle["output_file"] = f"predictions/stage21/{fname}"
        bundle["eligible_applied_ids"] = overridden_ids
        bundle["delta_jaccard_vs_champion"] = round(
            bundle["mean_jaccard"] - champ_bundle["mean_jaccard"], 6
        )
        variant_bundles[var_name] = bundle

    cand2_bundle["delta_jaccard_vs_champion"] = round(
        cand2_bundle["mean_jaccard"] - champ_bundle["mean_jaccard"], 6
    )

    triggered_details = []
    for eid in champ_triggered_ids:
        info = trigger_audit_by_id[eid]
        g_doms = raw_dev[eid]["risk_domains"]
        jc = _jaccard(g_doms, info["champ_domains"])
        jp = _jaccard(g_doms, info["pass2_domains"]) if info["pass2_exists"] else None
        triggered_details.append(
            {
                "example_id": eid,
                "triggers": info["champ_trigger"]["reasons"],
                "champ_pass1": info["champ_domains"],
                "v31_pass1": info["v31_domains"],
                "pass2_exists": info["pass2_exists"],
                "prompt_identical": info["prompt_identical"],
                "eligible_for_override": info["eligible_for_override"],
                "pass2_prediction": info["pass2_domains"],
                "changed_vs_champion": (
                    set(info["champ_domains"]) != set(info["pass2_domains"])
                    if info["eligible_for_override"]
                    else False
                ),
                "gold_evaluation_only": g_doms,
                "j_champion": round(jc, 4),
                "j_pass2": round(jp, 4) if jp is not None else None,
                "jaccard_delta": round(jp - jc, 4) if jp is not None else None,
            }
        )

    checksums_after = _sha16_map()
    if checksums_before != checksums_after:
        raise RuntimeError("Protected checksum mismatch detected!")

    report_payload = {
        "stage": "stage21_champion_selective_cand2_audit",
        "dev_count": len(dev_ids),
        "api_calls_made": 0,
        "trigger_evaluation": {
            "champ_triggered_count": len(champ_triggered_ids),
            "champ_triggered_ids": champ_triggered_ids,
            "v31_triggered_count": len(v31_triggered_ids),
            "v31_triggered_ids": v31_triggered_ids,
            "eligible_pass2_count": len(eligible_pass2_ids),
            "eligible_pass2_ids": eligible_pass2_ids,
            "missing_pass2_count": len(missing_pass2_ids),
            "missing_pass2_ids": missing_pass2_ids,
            "prompt_mismatch_count": len(prompt_mismatch_ids),
            "prompt_mismatch_ids": prompt_mismatch_ids,
            "champ_vs_v31_pass1_diffs": champ_vs_v31_diffs,
            "triggered_details": triggered_details,
        },
        "existing_champion": champ_bundle,
        "stage19_cand2_standalone": cand2_bundle,
        "stage21_variants": variant_bundles,
        "validations": validations,
        "protected_checksums_before": checksums_before,
        "protected_checksums_after": checksums_after,
        "checksums_all_unchanged": checksums_before == checksums_after,
    }

    out_json = REPORT_DIR / "champion_selective_audit.json"
    out_json.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")

    primary = variant_bundles["stage21_champ_plus_cand2_all"]
    print(f"Saved {out_json}")
    print(
        f"Triggers: champ={len(champ_triggered_ids)}, v31={len(v31_triggered_ids)}, "
        f"eligible={len(eligible_pass2_ids)}, missing={len(missing_pass2_ids)}, "
        f"mismatch={len(prompt_mismatch_ids)}"
    )
    print(
        f"Champion   : Jaccard={champ_bundle['mean_jaccard']:.6f} "
        f"Exact={champ_bundle['exact_count']}/143 "
        f"MicroF1={champ_bundle['micro_f1']:.4f} "
        f"MacroF1={champ_bundle['macro_f1']:.4f}"
    )
    print(
        f"Stage 21   : Jaccard={primary['mean_jaccard']:.6f} "
        f"({primary['delta_jaccard_vs_champion']:+.6f}) "
        f"Exact={primary['exact_count']}/143 "
        f"MicroF1={primary['micro_f1']:.4f} "
        f"MacroF1={primary['macro_f1']:.4f}"
    )
    print(f"Checksums match: {checksums_before == checksums_after}")


if __name__ == "__main__":
    main()
