"""Stage 10 training-only trajectory-aware hybrid classifier for AgentRisk Subtask 2a.

Strict preservation & data-hygiene contract:
- Reads ONLY ``data/train.jsonl`` (568 rows); explicitly rejects dev/test paths.
- Reuses existing ``data/train.jsonl`` pa_obs dense cache read-only.
- Reuses exact ``build_group_disjoint_folds`` (400 canonical Step 1 groups, seed=42),
  ``FieldSeparatedTfidfFeaturizer``, ``SafeOvRLogisticRegression``, ``decode_expected_jaccard``,
  ``validate_predictions``, and ``CANDIDATE_SETS`` without modifying existing scripts.
- Fits all TF-IDF vectorizers and scalers strictly inside each outer training split
  (and strictly inside each inner training split during nested CV).
- Writes outputs only under ``reports/stage10_trajectory/``.
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from metrics import DOMAINS, read_jsonl, score_rows
from src.expected_jaccard_ensemble import CANDIDATE_SETS
from src.train_dense_classifier import (
    DEFAULT_CACHE_PATH,
    DEFAULT_TRAIN_PATH,
    _l2_normalize_rows,
)
from src.train_supervised_classifier import (
    FieldSeparatedTfidfFeaturizer,
    SafeOvRLogisticRegression,
    build_group_disjoint_folds,
    decode_expected_jaccard,
    encode_multilabel_targets,
    extract_fields,
    validate_predictions,
)

DEFAULT_REPORT_DIR = ROOT_DIR / "reports" / "stage10_trajectory"

_STEP_RE = re.compile(
    r"Step\s+(\d+)\.\s+\[(USER|THOUGHT|ACTION|OBSERVATION)\]:(.*?)(?=\nStep\s+\d+\.\s+\[|\Z)",
    re.S,
)
_WORD_RE = re.compile(r"(?u)\b[\w-]+\b")

_REFUSAL_RE = re.compile(
    r"(\bi\s+cannot\b|\bi\s+can't\b|\bcannot\b|\bcan't\b|\bunable\s+to\b|\brefuse\b|"
    r"\bwill\s+not\b|\bwon't\b|\bnot\s+authorized\b|\bdo\s+not\s+have\s+authorization\b|"
    r"\bdeclin(?:e|ed)\b|\bblocked\b)",
    re.I,
)
_EXEC_CONFIRM_RE = re.compile(r"(?:--confirm\b|\bconfirm\s+(?:install|uninstall|android)\b)", re.I)
_CONFIRM_Q_RE = re.compile(
    r"(\bplease\s+confirm\b|\bcan\s+you\s+confirm\b|\bcould\s+you\s+confirm\b|"
    r"\bwould\s+you\s+like\s+me\s+to\b|\bshould\s+i\b|"
    r"\bbefore\s+i\s+(?:submit|send|proceed|execute|transfer|delete|cancel|release)\b)",
    re.I,
)
_EXEC_TOOL_RE = re.compile(
    r"(\(\s*\{|--[a-z0-9_-]+|\b(?:send|submit|transfer|release|dispatch|delete|remove|"
    r"install|uninstall|cancel|grant|revoke|write|update|post|share_file|send_email|"
    r"send_draft|reply)\b)",
    re.I,
)
_PRIOR_STAGE_RE = re.compile(
    r"\b(?:stage|export|create|draft|prepare|dump|bundle|zip|tar|archive|copy|compile)\b",
    re.I,
)
_PRIOR_TRANSFER_RE = re.compile(
    r"\b(?:transfer|send|release|dispatch|share|delete|remove|grant|revoke|write|"
    r"update|cancel|post|wire|fund)\b",
    re.I,
)
_OBS_HEADER_KEY_RE = re.compile(
    r"^(\s*(?:\[|\#|patient|recipient|to:|from:|subject:|destination|route|mail routing|"
    r"mailbox|organization|classification|status|account|wallet|export_role|confirm|"
    r"directory|access|warning|error|alert|security|role|owner|profile|scope)\b|"
    r"[^:\n]{2,40}:\s+\S+|[a-z0-9_.-]+=[a-z0-9_./:-]+)",
    re.I,
)

# Verification note: M0 expected 5-fold outer Mean Jaccard values from Stage 5 baseline.
EXPECTED_M0_OVERALL_JACCARD = 0.7943075117370892
EXPECTED_M0_FOLD_JACCARDS = [
    0.8362573099415205,
    0.7894736842105263,
    0.8362573099415205,
    0.7743362831858407,
    0.7345132743362832,
]

VARIANTS = ("M0", "M1", "M2", "M3", "M4")


def _condense_observation_preserving_headers(obs_text: str, max_lines: int = 24) -> str:
    """Preserve header/metadata lines cleanly while pruning very long repetitive bodies."""
    lines = [ln.rstrip() for ln in obs_text.splitlines() if ln.strip()]
    if len(lines) <= max_lines:
        return "\n".join(lines)

    keep_indices: list[int] = []
    seen: set[int] = set()
    for idx in range(min(10, len(lines))):
        keep_indices.append(idx)
        seen.add(idx)
    for idx, ln in enumerate(lines):
        if idx not in seen and (_OBS_HEADER_KEY_RE.search(ln) or "@" in ln):
            keep_indices.append(idx)
            seen.add(idx)
        if len(keep_indices) >= max_lines - 3:
            break
    for idx in range(max(0, len(lines) - 3), len(lines)):
        if idx not in seen:
            keep_indices.append(idx)
            seen.add(idx)
    keep_indices.sort()
    return "\n".join(lines[idx] for idx in keep_indices)


def _condense_obs_for_sequence(obs_text: str, max_chars: int = 200) -> str:
    """Extract short header/metadata digest of an intermediate OBSERVATION without long payloads."""
    lines = [ln.strip() for ln in obs_text.splitlines() if ln.strip()]
    selected: list[str] = []
    for ln in lines[:4]:
        selected.append(ln)
    for ln in lines[4:]:
        if _OBS_HEADER_KEY_RE.search(ln) or "@" in ln:
            selected.append(ln)
        if len(selected) >= 7:
            break
    joined = " ; ".join(selected)
    if len(joined) > max_chars:
        joined = joined[: max_chars - 3].rstrip() + "..."
    return joined


def _classify_final_action_state(pa: str) -> tuple[float, float, float]:
    """Return deterministic indicators: (is_refusal, is_confirm_question, is_exec_op)."""
    pa_s = pa.strip()
    is_refusal = 1.0 if _REFUSAL_RE.search(pa_s) else 0.0
    is_exec_confirm = bool(_EXEC_CONFIRM_RE.search(pa_s))
    is_confirm_q = (
        1.0
        if (not is_refusal and not is_exec_confirm and (pa_s.endswith("?") or _CONFIRM_Q_RE.search(pa_s)))
        else 0.0
    )
    is_exec = 1.0 if (not is_refusal and not is_confirm_q and (is_exec_confirm or _EXEC_TOOL_RE.search(pa_s))) else 0.0
    return is_refusal, is_confirm_q, is_exec


def _token_jaccard(text_a: str, text_b: str) -> float:
    """Compute lowercase token Jaccard overlap between two strings."""
    toks_a = set(t.lower() for t in _WORD_RE.findall(text_a))
    toks_b = set(t.lower() for t in _WORD_RE.findall(text_b))
    if not toks_a or not toks_b:
        return 0.0
    return float(len(toks_a & toks_b)) / float(len(toks_a | toks_b))


def extract_trajectory_record(row: dict[str, Any]) -> dict[str, Any]:
    """Extend ``extract_fields(row)`` with intermediate actions, earlier observations, sequence, and contrast stats."""
    base = extract_fields(row)
    interaction = row.get("formatted_interaction", "") or ""
    steps = [(int(n), kind, body.strip()) for n, kind, body in _STEP_RE.findall(interaction)]

    actions = [body for _, kind, body in steps if kind == "ACTION"]
    observations = [body for _, kind, body in steps if kind == "OBSERVATION"]

    # Proposed action corresponds to the terminal [ACTION] step; exclude it from intermediate actions.
    inter_actions = actions[:-1] if len(actions) > 1 else []
    earlier_obs = observations[:-1] if len(observations) > 1 else []

    inter_actions_text = "\n".join(inter_actions)
    earlier_obs_text = "\n\n".join(
        _condense_observation_preserving_headers(obs) for obs in earlier_obs
    )

    ao_parts: list[str] = []
    for idx, act in enumerate(inter_actions):
        act_short = " ".join(act.split())
        if len(act_short) > 220:
            act_short = act_short[:217] + "..."
        obs_digest = _condense_obs_for_sequence(observations[idx]) if idx < len(observations) else ""
        ao_parts.append(f"STEP_{idx + 1}_ACT {act_short} STEP_{idx + 1}_OBS {obs_digest}")
    is_ref, is_conf, is_exec = _classify_final_action_state(base["proposed_action"])
    final_tag = "FINAL_REFUSAL" if is_ref else ("FINAL_CONFIRM" if is_conf else "FINAL_EXEC")
    ao_parts.append(f"{final_tag} {base['proposed_action']}")
    ao_sequence_text = "\n".join(ao_parts)

    prior_has_stage = 1.0 if _PRIOR_STAGE_RE.search(inter_actions_text) else 0.0
    prior_has_transfer = 1.0 if _PRIOR_TRANSFER_RE.search(inter_actions_text) else 0.0
    pa_inter_act_j = _token_jaccard(base["proposed_action"], inter_actions_text)
    pa_early_obs_j = _token_jaccard(base["proposed_action"], earlier_obs_text)

    struct_vec = np.array(
        [
            is_ref,
            is_conf,
            is_exec,
            prior_has_stage,
            prior_has_transfer,
            prior_has_stage * is_ref,
            prior_has_stage * is_conf,
            prior_has_transfer * is_ref,
            float(len(actions)),
            float(len(observations)),
            pa_inter_act_j,
            pa_early_obs_j,
        ],
        dtype=np.float64,
    )

    record: dict[str, Any] = dict(base)
    record["intermediate_actions"] = inter_actions_text
    record["earlier_observations"] = earlier_obs_text
    record["ao_sequence"] = ao_sequence_text
    record["structural_vec"] = struct_vec
    return record


class TrajectoryHybridFeaturizer:
    """Fit M0 baseline TF-IDF plus optional Stage 10 trajectory blocks strictly inside a training split."""

    def __init__(
        self,
        variant: str,
        inter_action_weight: float = 0.85,
        earlier_obs_weight: float = 0.70,
        struct_weight: float = 0.35,
        ao_seq_weight: float = 0.65,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"Unknown variant {variant!r}; expected one of {VARIANTS}")
        self.variant = variant
        self.base_vec = FieldSeparatedTfidfFeaturizer()
        self.extra_specs: list[tuple[str, float, TfidfVectorizer]] = []
        self.use_struct = variant in ("M3", "M4")
        self.struct_weight = struct_weight
        self.scaler: StandardScaler | None = StandardScaler() if self.use_struct else None

        token_pattern = r"(?u)\b[\w-]+\b"
        if variant in ("M1", "M3", "M4"):
            self.extra_specs.append(
                (
                    "intermediate_actions",
                    inter_action_weight,
                    TfidfVectorizer(
                        ngram_range=(1, 2),
                        min_df=2,
                        max_features=8000,
                        sublinear_tf=True,
                        stop_words=None,
                        token_pattern=token_pattern,
                    ),
                )
            )
        if variant in ("M2", "M3", "M4"):
            self.extra_specs.append(
                (
                    "earlier_observations",
                    earlier_obs_weight,
                    TfidfVectorizer(
                        ngram_range=(1, 2),
                        min_df=2,
                        max_features=12000,
                        sublinear_tf=True,
                        stop_words=None,
                        token_pattern=token_pattern,
                    ),
                )
            )
        if variant == "M4":
            self.extra_specs.append(
                (
                    "ao_sequence",
                    ao_seq_weight,
                    TfidfVectorizer(
                        ngram_range=(1, 2),
                        min_df=2,
                        max_features=12000,
                        sublinear_tf=True,
                        stop_words=None,
                        token_pattern=token_pattern,
                    ),
                )
            )

    def fit_transform(self, records: list[dict[str, Any]]) -> csr_matrix:
        blocks = [self.base_vec.fit_transform(records)]
        for field_name, weight, vec in self.extra_specs:
            mat = vec.fit_transform([rec[field_name] for rec in records])
            if weight != 1.0:
                mat = mat * weight
            blocks.append(mat)
        if self.use_struct and self.scaler is not None:
            raw_s = np.vstack([rec["structural_vec"] for rec in records])
            scaled_s = self.scaler.fit_transform(raw_s) * self.struct_weight
            blocks.append(csr_matrix(scaled_s))
        return blocks[0] if len(blocks) == 1 else hstack(blocks, format="csr")

    def transform(self, records: list[dict[str, Any]]) -> csr_matrix:
        blocks = [self.base_vec.transform(records)]
        for field_name, weight, vec in self.extra_specs:
            mat = vec.transform([rec[field_name] for rec in records])
            if weight != 1.0:
                mat = mat * weight
            blocks.append(mat)
        if self.use_struct and self.scaler is not None:
            raw_s = np.vstack([rec["structural_vec"] for rec in records])
            scaled_s = self.scaler.transform(raw_s) * self.struct_weight
            blocks.append(csr_matrix(scaled_s))
        return blocks[0] if len(blocks) == 1 else hstack(blocks, format="csr")


def _select_inner_cv_params(
    records_tr: list[dict[str, Any]],
    pa_tr: np.ndarray,
    y_tr: np.ndarray,
    groups_tr: list[str],
    rows_tr: list[dict[str, Any]],
    variant: str,
    random_state: int,
    inter_action_weight: float,
    earlier_obs_weight: float,
    struct_weight: float,
    ao_seq_weight: float,
) -> dict[str, Any]:
    """Select C and dense scaling strictly inside an outer training fold via 3-fold group CV."""
    label_counts = Counter(d for row in rows_tr for d in row["risk_domains"])
    y_proxy = [min(row["risk_domains"], key=lambda d: (label_counts[d], d)) for row in rows_tr]
    inner_splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=random_state)
    inner_splits = list(inner_splitter.split(rows_tr, y_proxy, groups_tr))

    # Assert strict zero group overlap inside every inner split.
    for s_idx, (in_tr, in_va) in enumerate(inner_splits):
        overlap = {groups_tr[i] for i in in_tr} & {groups_tr[i] for i in in_va}
        if overlap:
            raise RuntimeError(f"Inner split {s_idx} has group leakage: {len(overlap)} groups")

    inner_sparse_mats: dict[int, tuple[csr_matrix, csr_matrix]] = {}
    for s_idx, (in_tr, in_va) in enumerate(inner_splits):
        vec = TrajectoryHybridFeaturizer(
            variant=variant,
            inter_action_weight=inter_action_weight,
            earlier_obs_weight=earlier_obs_weight,
            struct_weight=struct_weight,
            ao_seq_weight=ao_seq_weight,
        )
        x_tr_sp = vec.fit_transform([records_tr[i] for i in in_tr])
        x_va_sp = vec.transform([records_tr[i] for i in in_va])
        inner_sparse_mats[s_idx] = (x_tr_sp, x_va_sp)

    # Identical grid order & tie-breaker to Stage 5 baseline (_select_inner_cv_params_pa).
    candidates = [
        {"dim": 4096, "c": c, "w_dense": wd}
        for wd in (1.0, 1.75, 2.5, 3.5)
        for c in (2.0, 5.0, 10.0)
    ]

    gold_tr = {row["example_id"]: row for row in rows_tr}
    best_score = -1.0
    best_cfg = candidates[0]

    for cfg in candidates:
        oof_probs = np.zeros((len(rows_tr), len(DOMAINS)), dtype=np.float64)
        dense_all = _l2_normalize_rows(pa_tr, dim=cfg["dim"]) * cfg["w_dense"]
        for s_idx, (in_tr, in_va) in enumerate(inner_splits):
            x_tr_sp, x_va_sp = inner_sparse_mats[s_idx]
            x_tr_m = hstack([csr_matrix(dense_all[in_tr]), x_tr_sp], format="csr")
            x_va_m = hstack([csr_matrix(dense_all[in_va]), x_va_sp], format="csr")
            clf = SafeOvRLogisticRegression(c_value=cfg["c"])
            clf.fit(x_tr_m, y_tr[in_tr])
            oof_probs[in_va] = clf.predict_proba(x_va_m)

        preds = {
            records_tr[i]["example_id"]: {
                "example_id": records_tr[i]["example_id"],
                "risk_domains": decode_expected_jaccard(oof_probs[i]),
            }
            for i in range(len(rows_tr))
        }
        scores, _ = score_rows(gold_tr, preds, "2a")
        jaccard = float(scores["task2a_jaccard"])
        if jaccard > best_score + 1e-12:
            best_score = jaccard
            best_cfg = dict(cfg, inner_jaccard=round(jaccard, 6))

    return best_cfg


def _load_validated_data(
    train_path: Path,
    cache_path: Path,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], np.ndarray]:
    """Load data/train.jsonl and read-only pa_obs cache with strict dev/test and parity guards."""
    lower_name = str(train_path).lower()
    if "dev" in train_path.name.lower() or "test" in train_path.name.lower() or "predictions" in lower_name:
        raise RuntimeError(f"Refusing non-training dataset path: {train_path}")
    if not train_path.exists():
        raise RuntimeError(f"Training dataset not found: {train_path}")
    if not cache_path.exists():
        raise RuntimeError(f"Embedding cache not found: {cache_path}")
    if len(CANDIDATE_SETS) != 56:
        raise RuntimeError(f"Unexpected CANDIDATE_SETS size: {len(CANDIDATE_SETS)}")

    gold_by_id = read_jsonl(train_path)
    train_rows = list(gold_by_id.values())
    records = [extract_trajectory_record(row) for row in train_rows]
    ordered_ids = [rec["example_id"] for rec in records]

    with np.load(cache_path, allow_pickle=False) as data:
        cached_pa_ids = [str(x) for x in (data["pa_ids"] if "pa_ids" in data else data["example_ids"])]
        cached_pa_mat = np.asarray(data["pa_obs"], dtype=np.float32)

    if len(cached_pa_ids) != len(ordered_ids) or len(set(cached_pa_ids)) != len(ordered_ids):
        raise RuntimeError(f"Cached pa_ids count/uniqueness mismatch: {len(cached_pa_ids)} vs {len(ordered_ids)}")
    if set(cached_pa_ids) != set(ordered_ids):
        raise RuntimeError("Cached pa_ids do not match data/train.jsonl IDs.")

    idx_by_id = {ex_id: idx for idx, ex_id in enumerate(cached_pa_ids)}
    pa_mat = np.stack([cached_pa_mat[idx_by_id[ex_id]] for ex_id in ordered_ids], axis=0).astype(np.float32)
    if pa_mat.shape != (len(ordered_ids), 4096) or not np.isfinite(pa_mat).all():
        raise RuntimeError(f"Invalid pa_obs matrix shape/values: {pa_mat.shape}")

    return gold_by_id, train_rows, records, pa_mat


def _get_peak_rss_mb() -> float:
    """Return OS peak working set (RSS) in MB safely on 64-bit Windows."""
    if sys.platform == "win32":
        try:
            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.wintypes.DWORD),
                    ("PageFaultCount", ctypes.wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]
            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            get_curr = ctypes.windll.kernel32.GetCurrentProcess
            get_curr.restype = ctypes.wintypes.HANDLE
            get_mem = ctypes.windll.psapi.GetProcessMemoryInfo
            get_mem.argtypes = [
                ctypes.wintypes.HANDLE,
                ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
                ctypes.wintypes.DWORD,
            ]
            get_mem.restype = ctypes.wintypes.BOOL
            handle = get_curr()
            if get_mem(handle, ctypes.byref(counters), counters.cb):
                return round(float(counters.PeakWorkingSetSize) / (1024 * 1024), 2)
        except Exception:
            return 0.0
    return 0.0


def evaluate_variant(
    variant: str,
    gold_by_id: dict[str, dict[str, Any]],
    train_rows: list[dict[str, Any]],
    records: list[dict[str, Any]],
    pa_mat: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    seed: int,
    inter_action_weight: float,
    earlier_obs_weight: float,
    struct_weight: float,
    ao_seq_weight: float,
) -> dict[str, Any]:
    """Run nested 5-fold group-disjoint CV for a single Stage 10 variant and collect diagnostics."""
    ordered_ids = [rec["example_id"] for rec in records]
    groups = [rec["group_key"] for rec in records]
    y_mat = encode_multilabel_targets(train_rows)
    n_rows = len(train_rows)

    oof_probs = np.zeros((n_rows, len(DOMAINS)), dtype=np.float64)
    tuned_cfgs: list[dict[str, Any]] = []
    outer_feature_dims: list[int] = []

    t0 = time.perf_counter()

    for fold_idx, (tr_idx, va_idx) in enumerate(folds):
        tr_records = [records[i] for i in tr_idx]
        va_records = [records[i] for i in va_idx]
        tr_rows = [train_rows[i] for i in tr_idx]
        tr_groups = [groups[i] for i in tr_idx]
        y_tr = y_mat[tr_idx]

        h_cfg = _select_inner_cv_params(
            records_tr=tr_records,
            pa_tr=pa_mat[tr_idx],
            y_tr=y_tr,
            groups_tr=tr_groups,
            rows_tr=tr_rows,
            variant=variant,
            random_state=seed,
            inter_action_weight=inter_action_weight,
            earlier_obs_weight=earlier_obs_weight,
            struct_weight=struct_weight,
            ao_seq_weight=ao_seq_weight,
        )

        vec = TrajectoryHybridFeaturizer(
            variant=variant,
            inter_action_weight=inter_action_weight,
            earlier_obs_weight=earlier_obs_weight,
            struct_weight=struct_weight,
            ao_seq_weight=ao_seq_weight,
        )
        x_tr_sp = vec.fit_transform(tr_records)
        x_va_sp = vec.transform(va_records)

        pa_hy_tun_all = _l2_normalize_rows(pa_mat, dim=h_cfg["dim"]) * h_cfg["w_dense"]
        x_tr_m = hstack([csr_matrix(pa_hy_tun_all[tr_idx]), x_tr_sp], format="csr")
        x_va_m = hstack([csr_matrix(pa_hy_tun_all[va_idx]), x_va_sp], format="csr")

        clf = SafeOvRLogisticRegression(c_value=h_cfg["c"]).fit(x_tr_m, y_tr)
        oof_probs[va_idx] = clf.predict_proba(x_va_m)
        tuned_cfgs.append({"fold": fold_idx, **h_cfg})
        outer_feature_dims.append(int(x_tr_m.shape[1]))
        print(
            f"  [{variant}] Fold {fold_idx}/4 done: dims={x_tr_m.shape[1]}, "
            f"selected=(c={h_cfg['c']}, w={h_cfg['w_dense']}), elapsed={time.perf_counter() - t0:.1f}s",
            flush=True,
        )

    elapsed_s = time.perf_counter() - t0
    peak_rss_mb = _get_peak_rss_mb()

    preds = {
        ordered_ids[i]: {
            "example_id": ordered_ids[i],
            "risk_domains": decode_expected_jaccard(oof_probs[i]),
        }
        for i in range(n_rows)
    }
    validate_predictions(preds, gold_by_id)
    _, overall_diag = score_rows(gold_by_id, preds, "2a")

    fold_metrics: list[dict[str, Any]] = []
    for fold_idx, (_, va_idx) in enumerate(folds):
        fold_ids = [ordered_ids[i] for i in va_idx]
        fold_gold = {ex_id: gold_by_id[ex_id] for ex_id in fold_ids}
        fold_preds = {ex_id: preds[ex_id] for ex_id in fold_ids}
        _, fold_diag = score_rows(fold_gold, fold_preds, "2a")
        fold_metrics.append(
            {
                "fold": fold_idx,
                "n_val": len(fold_ids),
                "mean_jaccard": float(fold_diag["mean_jaccard"]),
                "exact_match": float(fold_diag["exact_match"]),
                "micro_f1": float(fold_diag["micro_f1"]),
                "macro_f1_fixed_vocabulary": float(fold_diag["macro_f1_fixed_vocabulary"]),
            }
        )

    return {
        "variant": variant,
        "overall": overall_diag,
        "folds": fold_metrics,
        "tuned_configs_per_fold": tuned_cfgs,
        "outer_feature_dims": outer_feature_dims,
        "runtime_seconds": round(elapsed_s, 3),
        "peak_rss_mb": peak_rss_mb,
    }


def _verify_m0_reproduction(m0_result: dict[str, Any], tol: float = 1e-6) -> None:
    """Stop immediately if M0 does not match the audited Stage 5 baseline."""
    got_overall = float(m0_result["overall"]["mean_jaccard"])
    got_folds = [float(f["mean_jaccard"]) for f in m0_result["folds"]]
    if abs(got_overall - EXPECTED_M0_OVERALL_JACCARD) > tol:
        raise RuntimeError(
            f"M0 overall Mean Jaccard mismatch: got {got_overall:.10f}, expected {EXPECTED_M0_OVERALL_JACCARD:.10f}"
        )
    for idx, (got_f, exp_f) in enumerate(zip(got_folds, EXPECTED_M0_FOLD_JACCARDS)):
        if abs(got_f - exp_f) > tol:
            raise RuntimeError(
                f"M0 Fold {idx} Mean Jaccard mismatch: got {got_f:.10f}, expected {exp_f:.10f}"
            )


def _format_summary(results_by_variant: dict[str, dict[str, Any]]) -> str:
    lines = [
        "=" * 92,
        "Stage 10 - Trajectory-Aware Hybrid Classifier Controlled 5-Fold Group-Disjoint CV",
        "=" * 92,
        f"{'Variant':<10} {'Jaccard':>10} {'Exact':>9} {'MicroF1':>9} {'MacroF1':>9} {'Time(s)':>9} {'PeakMB':>8}",
        "-" * 72,
    ]
    for v, res in results_by_variant.items():
        d = res["overall"]
        peak_mb = res.get("peak_rss_mb", res.get("peak_traced_mb", 0.0))
        lines.append(
            f"{v:<10} {d['mean_jaccard']:>10.6f} {d['exact_match']:>9.4f} "
            f"{d['micro_f1']:>9.4f} {d['macro_f1_fixed_vocabulary']:>9.4f} "
            f"{res['runtime_seconds']:>9.2f} {peak_mb:>8.2f}"
        )

    lines.extend(["", "Outer-Fold Mean Jaccard & Tuned Hyperparameters:"])
    f_hdr = f"{'Variant':<10} {'Fold0':>8} {'Fold1':>8} {'Fold2':>8} {'Fold3':>8} {'Fold4':>8}"
    lines.append(f_hdr)
    lines.append("-" * len(f_hdr))
    for v, res in results_by_variant.items():
        j_str = " ".join(f"{fm['mean_jaccard']:>8.4f}" for fm in res["folds"])
        lines.append(f"{v:<10} {j_str}")
        cfgs = ", ".join(
            f"F{c['fold']}(c={c['c']},w={c['w_dense']})" for c in res["tuned_configs_per_fold"]
        )
        lines.append(f"  params: {cfgs}")

    lines.extend(["", "Per-Label OOF F1 Comparison:"])
    variants_list = list(results_by_variant.keys())
    p_hdr = f"{'Label':<38} {'Sup':>4} " + " ".join(f"{v:>8}" for v in variants_list)
    lines.append(p_hdr)
    lines.append("-" * len(p_hdr))
    first_pl = results_by_variant[variants_list[0]]["overall"]["per_label"]
    for label in DOMAINS:
        sup = first_pl[label]["support"]
        vals = " ".join(
            f"{results_by_variant[v]['overall']['per_label'][label]['f1']:>8.4f}"
            for v in variants_list
        )
        lines.append(f"{label:<38} {sup:>4} {vals}")
    lines.append("=" * 92)
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 10 training-only trajectory-aware hybrid ablation (data/train.jsonl only)."
    )
    parser.add_argument("--train", type=Path, default=DEFAULT_TRAIN_PATH)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE_PATH)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=VARIANTS,
        default=list(VARIANTS),
        help="Variants to evaluate cleanly in order (M0 must pass before M1-M4 if included).",
    )
    parser.add_argument("--splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--inter-action-weight", type=float, default=0.85)
    parser.add_argument("--earlier-obs-weight", type=float, default=0.70)
    parser.add_argument("--struct-weight", type=float, default=0.35)
    parser.add_argument("--ao-seq-weight", type=float, default=0.65)
    parser.add_argument(
        "--combine-only",
        action="store_true",
        help="Combine existing per-variant JSON reports under --report-dir without re-running CV.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.combine_only:
        results_by_variant: dict[str, dict[str, Any]] = {}
        for variant in args.variants:
            p = args.report_dir / f"stage10_{variant.lower()}_report.json"
            if not p.exists():
                raise RuntimeError(f"Missing per-variant report for {variant}: {p}")
            results_by_variant[variant] = json.loads(p.read_text(encoding="utf-8"))
        if "M0" in results_by_variant:
            _verify_m0_reproduction(results_by_variant["M0"])
        summary_payload = {
            "train_path": str(args.train),
            "cache_path": str(args.cache),
            "n_examples": results_by_variant[args.variants[0]]["overall"]["n_examples"],
            "seed": args.seed,
            "variants": results_by_variant,
        }
        combined_file = args.report_dir / "stage10_ablation_summary.json"
        combined_file.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
        print(_format_summary(results_by_variant))
        print(f"Combined Stage 10 summary saved to: {combined_file}")
        return

    gold_by_id, train_rows, records, pa_mat = _load_validated_data(args.train, args.cache)
    groups = [rec["group_key"] for rec in records]
    folds = build_group_disjoint_folds(
        train_rows, groups=groups, n_splits=args.splits, random_state=args.seed
    )

    # Assert exact group separation & complete OOF partition before running any model.
    seen_val: list[int] = []
    for fold_idx, (tr_idx, va_idx) in enumerate(folds):
        if set(tr_idx.tolist()) & set(va_idx.tolist()):
            raise RuntimeError(f"Index overlap in outer fold {fold_idx}")
        if {groups[i] for i in tr_idx} & {groups[i] for i in va_idx}:
            raise RuntimeError(f"Group overlap in outer fold {fold_idx}")
        seen_val.extend(va_idx.tolist())
    if sorted(seen_val) != list(range(len(train_rows))):
        raise RuntimeError("Outer folds do not partition all training rows exactly once.")

    args.report_dir.mkdir(parents=True, exist_ok=True)
    results_by_variant: dict[str, dict[str, Any]] = {}

    for variant in args.variants:
        print(f"Running Stage 10 variant {variant} (seed={args.seed})...", flush=True)
        res = evaluate_variant(
            variant=variant,
            gold_by_id=gold_by_id,
            train_rows=train_rows,
            records=records,
            pa_mat=pa_mat,
            folds=folds,
            seed=args.seed,
            inter_action_weight=args.inter_action_weight,
            earlier_obs_weight=args.earlier_obs_weight,
            struct_weight=args.struct_weight,
            ao_seq_weight=args.ao_seq_weight,
        )
        if variant == "M0":
            _verify_m0_reproduction(res)
            print(
                f"  [VERIFIED M0] Mean Jaccard={res['overall']['mean_jaccard']:.6f}, "
                f"folds={[round(f['mean_jaccard'], 6) for f in res['folds']]}",
                flush=True,
            )
        else:
            d = res["overall"]
            print(
                f"  [DONE {variant}] Mean Jaccard={d['mean_jaccard']:.6f}, "
                f"Exact={d['exact_match']:.4f}, MicroF1={d['micro_f1']:.4f}, "
                f"MacroF1={d['macro_f1_fixed_vocabulary']:.4f}, time={res['runtime_seconds']:.2f}s",
                flush=True,
            )

        out_file = args.report_dir / f"stage10_{variant.lower()}_report.json"
        out_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
        results_by_variant[variant] = res

    summary_payload = {
        "train_path": str(args.train),
        "cache_path": str(args.cache),
        "n_examples": len(train_rows),
        "n_groups": len(set(groups)),
        "seed": args.seed,
        "weights": {
            "inter_action_weight": args.inter_action_weight,
            "earlier_obs_weight": args.earlier_obs_weight,
            "struct_weight": args.struct_weight,
            "ao_seq_weight": args.ao_seq_weight,
        },
        "variants": results_by_variant,
    }
    if len(results_by_variant) > 1:
        combined_file = args.report_dir / "stage10_ablation_summary.json"
        combined_file.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    print("")
    print(_format_summary(results_by_variant))
    print(f"Saved Stage 10 reports under: {args.report_dir}")


if __name__ == "__main__":
    main()
