"""Stage 19 Candidate 2: Controlled Development-Set Evaluation (`n = 143`).

Strict preservation & leakage-prevention contract:
- Imports frozen trigger logic (``evaluate_candidate2_triggers``) and
  ``ADJUDICATION_PROMPT_V1`` directly from ``src/run_stage19_candidate2.py``
  without modifying that file or tuning anything on dev.
- Reuses existing ``predictions/nvidia_v3_1_qwen35b_k3_t00_dev.jsonl`` read-only
  as Pass 1 for all 143 dev examples.
- Strips ``risk_domains``, ``risk_severity``, and ``risk_drivers`` from every dev
  row before trigger evaluation and Pass 2 inference.
- Writes outputs ONLY under ``predictions/stage19/candidate2_audit/`` and
  ``reports/stage19/candidate2_audit/``.
- Leaves the 0.946387 Champion, Stage 15 files, and Stage 18 files untouched.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from metrics import DOMAINS, read_jsonl, score_rows
from src.expected_jaccard_ensemble import NO_MATERIAL_HARM
from src.groq_baseline import _sync_failure_log, setup_logger
from src.nvidia_fewshot import (
    NVIDIA_BASE_URL,
    predict_example_nvidia,
    verify_model_available,
)
from src.nvidia_fewshot_v3_1 import DEFAULT_MODEL
from src.run_stage14_qwen_rag import (
    _compute_detailed_per_label,
    _jaccard,
    _load_existing_predictions,
)
from src.run_stage19_candidate2 import (
    ADJUDICATION_PROMPT_V1,
    _build_adjudication_user_prompt,
    _sha16_map,
    _strip_gold,
    evaluate_candidate2_triggers,
)
from src.train_supervised_classifier import validate_predictions

DEFAULT_DEV_PATH = ROOT_DIR / "data" / "dev.jsonl"
DEFAULT_PASS1_DEV_PATH = ROOT_DIR / "predictions" / "nvidia_v3_1_qwen35b_k3_t00_dev.jsonl"
DEFAULT_CHAMPION_DEV_PATH = ROOT_DIR / "predictions" / "ensemble_qwen35b_v3_1_t00_t02_v2_dev.jsonl"
DEFAULT_PRED_DIR = ROOT_DIR / "predictions" / "stage19" / "candidate2_audit"
DEFAULT_REPORT_DIR = ROOT_DIR / "reports" / "stage19" / "candidate2_audit"


def _load_unlabeled_dev_and_pass1(
    dev_path: Path,
    pass1_path: Path,
) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    """Read dev rows stripping all gold fields immediately, and load validated Pass 1 preds."""
    raw_dev = read_jsonl(dev_path)
    unlabeled_rows = [_strip_gold(r) for r in raw_dev.values()]
    if len(unlabeled_rows) != 143 or len({r["example_id"] for r in unlabeled_rows}) != 143:
        raise RuntimeError(f"Expected 143 unique dev examples, got {len(unlabeled_rows)}")

    pass1_raw = _load_existing_predictions(pass1_path)
    valid_domains = set(DOMAINS)
    pass1_map: dict[str, list[str]] = {}
    for u in unlabeled_rows:
        eid = u["example_id"]
        if eid not in pass1_raw:
            raise RuntimeError(f"Pass 1 prediction missing dev example {eid}")
        doms = pass1_raw[eid]["risk_domains"]
        if not isinstance(doms, list) or not (1 <= len(doms) <= 2) or len(set(doms)) != len(doms):
            raise RuntimeError(f"Invalid Pass 1 labels for {eid}: {doms!r}")
        if any(d not in valid_domains for d in doms):
            raise RuntimeError(f"Unknown domain in Pass 1 for {eid}: {doms!r}")
        if NO_MATERIAL_HARM in doms and len(doms) > 1:
            raise RuntimeError(f"NMH exclusivity violated in Pass 1 for {eid}: {doms!r}")
        pass1_map[eid] = list(doms)
    return unlabeled_rows, pass1_map


def _validate_dev_records(preds_by_id: dict[str, dict[str, Any]], expected_ids: list[str], path: Path) -> dict[str, Any]:
    valid_domains = set(DOMAINS)
    seen = set(preds_by_id.keys())
    exp_set = set(expected_ids)
    missing = [eid for eid in expected_ids if eid not in seen]
    extra = sorted(seen - exp_set)

    raw_lines = 0
    raw_ids: list[str] = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            raw_lines += 1
            raw_ids.append(json.loads(line)["example_id"])
    dup_count = len(raw_ids) - len(set(raw_ids))

    invalid: list[str] = []
    for eid in expected_ids:
        if eid not in preds_by_id:
            continue
        lbls = preds_by_id[eid].get("risk_domains")
        if not isinstance(lbls, list) or not (1 <= len(lbls) <= 2) or len(set(lbls)) != len(lbls):
            invalid.append(f"{eid}: invalid cardinality {lbls!r}")
            continue
        if any(lbl not in valid_domains for lbl in lbls):
            invalid.append(f"{eid}: unknown domain {lbls!r}")
        if NO_MATERIAL_HARM in lbls and len(lbls) > 1:
            invalid.append(f"{eid}: NMH exclusivity violated {lbls!r}")

    return {
        "expected_count": len(expected_ids),
        "completed_count": len(seen & exp_set),
        "raw_line_count": raw_lines,
        "duplicate_id_count": dup_count,
        "missing_count": len(missing),
        "missing_ids": missing,
        "extra_count": len(extra),
        "extra_ids": extra,
        "invalid_count": len(invalid),
        "invalid_errors": invalid,
        "is_valid_complete": (len(missing) == 0 and len(extra) == 0 and len(invalid) == 0 and dup_count == 0),
    }


def cmd_preflight(args: argparse.Namespace) -> None:
    """Phase 1 & 2: Verify leakage-free dev triggers (zero dev gold access, zero API calls)."""
    load_dotenv(ROOT_DIR / ".env")
    api_key_present = bool((os.getenv("NVIDIA_API_KEY") or "").strip())
    checksums_before = _sha16_map()

    unlabeled_rows, pass1_map = _load_unlabeled_dev_and_pass1(args.dev, args.pass1)

    triggered_items: list[dict[str, Any]] = []
    t1_cnt = t2_cnt = t3_cnt = 0
    prompt_chars: list[int] = []
    for u in unlabeled_rows:
        eid = u["example_id"]
        # Strict assertion inside evaluate_candidate2_triggers ensures zero gold fields
        trig = evaluate_candidate2_triggers(u, pass1_map[eid])
        if trig["t1"]:
            t1_cnt += 1
        if trig["t2"]:
            t2_cnt += 1
        if trig["t3"]:
            t3_cnt += 1
        if trig["triggered"]:
            p_txt = _build_adjudication_user_prompt(u, pass1_map[eid], trig)
            prompt_chars.append(len(p_txt))
            triggered_items.append(
                {
                    "example_id": eid,
                    "pass1_v3_1": pass1_map[eid],
                    "reasons": trig["reasons"],
                    "prompt_chars": len(p_txt),
                }
            )

    args.report_dir.mkdir(parents=True, exist_ok=True)
    preflight = {
        "stage": "stage19_candidate2_dev_preflight",
        "model": args.model,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "dev_count": len(unlabeled_rows),
        "pass1_source": str(args.pass1.relative_to(ROOT_DIR)).replace("\\", "/"),
        "gold_fields_stripped_before_trigger": True,
        "nvidia_api_key_present": api_key_present,
        "triggered_count": len(triggered_items),
        "coverage_pct": round(100.0 * len(triggered_items) / len(unlabeled_rows), 2),
        "t1_count": t1_cnt,
        "t2_count": t2_cnt,
        "t3_count": t3_cnt,
        "prompt_mean_chars": round(sum(prompt_chars) / len(prompt_chars), 1) if prompt_chars else 0.0,
        "prompt_max_chars": max(prompt_chars) if prompt_chars else 0,
        "triggered_examples": triggered_items,
        "protected_checksums_before": checksums_before,
        "protected_checksums_after": _sha16_map(),
    }
    out_path = args.report_dir / "dev_preflight.json"
    out_path.write_text(json.dumps(preflight, indent=2), encoding="utf-8")
    print(json.dumps(preflight, indent=2))


def cmd_infer(args: argparse.Namespace) -> None:
    """Phase 3: Run Pass 2 ONLY for label-blind triggered dev examples."""
    load_dotenv(ROOT_DIR / ".env")
    api_key = (os.getenv("NVIDIA_API_KEY") or "").strip()
    if not api_key:
        raise ValueError("NVIDIA_API_KEY not found in .env or environment variables.")

    checksums_before = _sha16_map()
    unlabeled_rows, pass1_map = _load_unlabeled_dev_and_pass1(args.dev, args.pass1)
    dev_ids = [u["example_id"] for u in unlabeled_rows]

    triggered_items: list[tuple[dict[str, Any], list[str], dict[str, Any]]] = []
    for u in unlabeled_rows:
        eid = u["example_id"]
        trig = evaluate_candidate2_triggers(u, pass1_map[eid])
        if trig["triggered"]:
            triggered_items.append((u, pass1_map[eid], trig))

    args.pred_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)

    p2_raw_path = args.pred_dir / "dev_pass2_triggered.jsonl"
    comb_out_path = args.pred_dir / "dev_audited_143.jsonl"
    fail_path = args.pred_dir / "dev_pass2_failures.jsonl"
    log_path = args.report_dir / "dev_infer.log"
    logger = setup_logger(log_path)

    existing_p2 = _load_existing_predictions(p2_raw_path)
    done_p2_ids = set(existing_p2.keys())
    logger.info(
        "Dev Candidate 2 Pass 2 | dev_total=%d | triggered=%d | already_done=%d",
        len(unlabeled_rows),
        len(triggered_items),
        len(done_p2_ids & {u['example_id'] for u, _, _ in triggered_items}),
    )

    format_mode = "json_schema"
    http_timeout = httpx.Timeout(args.timeout, connect=15.0)
    latencies: list[float] = []
    succeeded = 0
    failed_entries: list[tuple[str, str]] = []
    consecutive_failures = 0
    aborted_reason: str | None = None
    t_start = time.perf_counter()

    with (
        httpx.Client(timeout=http_timeout) as client,
        p2_raw_path.open("a", encoding="utf-8") as p2_out,
        fail_path.open("a", encoding="utf-8") as fail_out,
    ):
        if not args.skip_model_check:
            verify_model_available(client, args.base_url, api_key, args.model, logger)

        for idx, (u, p1_domains, trig) in enumerate(triggered_items, 1):
            eid = u["example_id"]
            if eid in done_p2_ids:
                continue
            user_prompt = _build_adjudication_user_prompt(u, p1_domains, trig)
            t_req = time.perf_counter()
            domains, error_msg, format_mode = predict_example_nvidia(
                client=client,
                base_url=args.base_url,
                api_key=api_key,
                model=args.model,
                system_prompt=ADJUDICATION_PROMPT_V1,
                user_prompt=user_prompt,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                max_retries=args.max_retries,
                base_backoff=args.base_backoff,
                format_mode=format_mode,
                disable_thinking=False,
                logger=logger,
                ex_id=eid,
            )
            req_s = time.perf_counter() - t_req
            latencies.append(req_s)

            if domains is None:
                failed_entries.append((eid, error_msg or "Unknown failure"))
                consecutive_failures += 1
                fail_out.write(
                    json.dumps(
                        {
                            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                            "example_id": eid,
                            "error": error_msg or "Unknown failure",
                        }
                    )
                    + "\n"
                )
                fail_out.flush()
                logger.error("[%d/%d] %s FAILED (%.1fs): %s", idx, len(triggered_items), eid, req_s, error_msg)
                if consecutive_failures >= args.max_consecutive_failures:
                    aborted_reason = f"Stopped early after {consecutive_failures} consecutive failures; last={error_msg}"
                    logger.error(aborted_reason)
                    break
            else:
                consecutive_failures = 0
                p2_out.write(json.dumps({"example_id": eid, "risk_domains": domains}) + "\n")
                p2_out.flush()
                done_p2_ids.add(eid)
                existing_p2[eid] = {"example_id": eid, "risk_domains": domains}
                succeeded += 1
                logger.info(
                    "[%d/%d] %s (%.1fs) | p1=%s -> p2=%s | reasons=%s",
                    idx,
                    len(triggered_items),
                    eid,
                    req_s,
                    p1_domains,
                    domains,
                    trig["reasons"],
                )
            if args.delay > 0 and idx < len(triggered_items):
                time.sleep(args.delay)

    _sync_failure_log(fail_path, done_p2_ids)
    trig_ids = [u["example_id"] for u, _, _ in triggered_items]
    p2_validation = _validate_dev_records(existing_p2, trig_ids, p2_raw_path)
    if not p2_validation["is_valid_complete"]:
        raise RuntimeError(f"Pass 2 triggered outputs incomplete or invalid: {p2_validation}")

    with comb_out_path.open("w", encoding="utf-8") as comb:
        for u in unlabeled_rows:
            eid = u["example_id"]
            final_doms = existing_p2[eid]["risk_domains"] if eid in existing_p2 else pass1_map[eid]
            comb.write(json.dumps({"example_id": eid, "risk_domains": final_doms}) + "\n")

    comb_preds = _load_existing_predictions(comb_out_path)
    comb_validation = _validate_dev_records(comb_preds, dev_ids, comb_out_path)
    if not comb_validation["is_valid_complete"]:
        raise RuntimeError(f"Combined 143 dev audited outputs invalid: {comb_validation}")

    log_text = log_path.read_text(encoding="utf-8") if log_path.exists() else ""
    meta = {
        "stage": "stage19_candidate2_dev_infer",
        "model": args.model,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "dev_total": len(dev_ids),
        "triggered_count": len(trig_ids),
        "succeeded_this_run": succeeded,
        "failed_this_run": len(failed_entries),
        "aborted_reason": aborted_reason,
        "runtime_seconds": round(time.perf_counter() - t_start, 2),
        "mean_latency_s": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
        "log_retry_warnings": log_text.count("Retrying in"),
        "log_429_count": log_text.count("HTTP 429"),
        "log_error_lines": log_text.count(" ERROR "),
        "pass2_validation": p2_validation,
        "combined_validation": comb_validation,
        "protected_checksums_before": checksums_before,
        "protected_checksums_after": _sha16_map(),
    }
    (args.report_dir / "dev_infer_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


def cmd_evaluate(args: argparse.Namespace) -> None:
    """Phase 4: Offline dev evaluation against gold, V3.1 t=0.0, and Champion."""
    checksums_before = _sha16_map()
    gold = read_jsonl(args.dev)
    dev_ids = list(gold.keys())
    v31_preds = read_jsonl(args.pass1)
    champ_preds = read_jsonl(args.champion)
    aud_path = args.pred_dir / "dev_audited_143.jsonl"
    aud_preds = _load_existing_predictions(aud_path)

    comb_val = _validate_dev_records(aud_preds, dev_ids, aud_path)
    if not comb_val["is_valid_complete"]:
        raise RuntimeError(f"Invalid audited dev predictions: {comb_val}")
    validate_predictions(aud_preds, gold)

    p_v31, d_v31 = score_rows(gold, v31_preds, "2a")
    p_aud, d_aud = score_rows(gold, aud_preds, "2a")
    p_chp, d_chp = score_rows(gold, champ_preds, "2a")

    improved, worsened, tied_diff = [], [], []
    unchanged = 0
    for eid in dev_ids:
        g = gold[eid]["risk_domains"]
        a = v31_preds[eid]["risk_domains"]
        b = aud_preds[eid]["risk_domains"]
        if set(a) == set(b):
            unchanged += 1
            continue
        trig = evaluate_candidate2_triggers(_strip_gold(gold[eid]), a)
        ja, jb = _jaccard(g, a), _jaccard(g, b)
        entry = {
            "example_id": eid,
            "triggers": trig["reasons"],
            "gold": g,
            "v3_1": a,
            "candidate2": b,
            "champion_3way": champ_preds[eid]["risk_domains"],
            "j_v3_1": round(ja, 4),
            "j_candidate2": round(jb, 4),
            "delta_vs_v3_1": round(jb - ja, 4),
        }
        if jb > ja + 1e-12:
            improved.append(entry)
        elif jb < ja - 1e-12:
            worsened.append(entry)
        else:
            tied_diff.append(entry)

    meta_path = args.report_dir / "dev_infer_meta.json"
    infer_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    res = {
        "stage": "stage19_candidate2_dev_evaluation",
        "dev_count": len(dev_ids),
        "v3_1_baseline": {
            "mean_jaccard": p_v31["task2a_jaccard"],
            "exact_match": d_v31["exact_match"],
            "exact_count": round(d_v31["exact_match"] * len(dev_ids)),
            "micro_f1": d_v31["micro_f1"],
            "macro_f1": d_v31["macro_f1_fixed_vocabulary"],
            "per_label": _compute_detailed_per_label(gold, v31_preds),
        },
        "candidate2_audited": {
            "mean_jaccard": p_aud["task2a_jaccard"],
            "exact_match": d_aud["exact_match"],
            "exact_count": round(d_aud["exact_match"] * len(dev_ids)),
            "micro_f1": d_aud["micro_f1"],
            "macro_f1": d_aud["macro_f1_fixed_vocabulary"],
            "per_label": _compute_detailed_per_label(gold, aud_preds),
        },
        "champion_3way": {
            "mean_jaccard": p_chp["task2a_jaccard"],
            "exact_match": d_chp["exact_match"],
            "exact_count": round(d_chp["exact_match"] * len(dev_ids)),
            "micro_f1": d_chp["micro_f1"],
            "macro_f1": d_chp["macro_f1_fixed_vocabulary"],
            "per_label": _compute_detailed_per_label(gold, champ_preds),
        },
        "delta_vs_v3_1": round(p_aud["task2a_jaccard"] - p_v31["task2a_jaccard"], 6),
        "delta_vs_champion": round(p_aud["task2a_jaccard"] - p_chp["task2a_jaccard"], 6),
        "paired_vs_v3_1": {
            "unchanged_count": unchanged,
            "improved_count": len(improved),
            "worsened_count": len(worsened),
            "tied_diff_count": len(tied_diff),
            "improved": improved,
            "worsened": worsened,
            "tied_diff": tied_diff,
        },
        "validation": comb_val,
        "inference_stats": infer_meta,
        "protected_checksums_before": checksums_before,
        "protected_checksums_after": _sha16_map(),
    }
    res_path = args.report_dir / "dev_results.json"
    res_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved {res_path}")
    print(f"V3.1 t=0.0  : Jaccard={p_v31['task2a_jaccard']:.6f} Exact={round(d_v31['exact_match']*143)}/143 MicroF1={d_v31['micro_f1']:.4f} MacroF1={d_v31['macro_f1_fixed_vocabulary']:.4f}")
    print(f"Candidate 2 : Jaccard={p_aud['task2a_jaccard']:.6f} Exact={round(d_aud['exact_match']*143)}/143 MicroF1={d_aud['micro_f1']:.4f} MacroF1={d_aud['macro_f1_fixed_vocabulary']:.4f} (vs V3.1={p_aud['task2a_jaccard']-p_v31['task2a_jaccard']:+.6f}, vs Champ={p_aud['task2a_jaccard']-p_chp['task2a_jaccard']:+.6f})")
    print(f"Champion 3w : Jaccard={p_chp['task2a_jaccard']:.6f} Exact={round(d_chp['exact_match']*143)}/143 MicroF1={d_chp['micro_f1']:.4f} MacroF1={d_chp['macro_f1_fixed_vocabulary']:.4f}")
    print(f"Changed vs V3.1: total={len(improved)+len(worsened)+len(tied_diff)} (imp={len(improved)}, wor={len(worsened)}, tie={len(tied_diff)}, unchanged={unchanged})")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 19 Candidate 2 Controlled Dev Evaluation")
    parser.add_argument("--mode", choices=("preflight", "infer", "evaluate"), required=True)
    parser.add_argument("--dev", type=Path, default=DEFAULT_DEV_PATH)
    parser.add_argument("--pass1", type=Path, default=DEFAULT_PASS1_DEV_PATH)
    parser.add_argument("--champion", type=Path, default=DEFAULT_CHAMPION_DEV_PATH)
    parser.add_argument("--pred-dir", type=Path, default=DEFAULT_PRED_DIR)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--base-url", default=NVIDIA_BASE_URL)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--delay", type=float, default=5.0)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--max-retries", type=int, default=6)
    parser.add_argument("--base-backoff", type=float, default=15.0)
    parser.add_argument("--max-consecutive-failures", type=int, default=3)
    parser.add_argument("--skip-model-check", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "preflight":
        cmd_preflight(args)
    elif args.mode == "infer":
        cmd_infer(args)
    elif args.mode == "evaluate":
        cmd_evaluate(args)


if __name__ == "__main__":
    main()
