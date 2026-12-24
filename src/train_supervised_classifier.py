"""Training-only 5-fold group-disjoint supervised prototype for AgentRisk Subtask 2a.

Strict data-hygiene contract:
- Reads ONLY ``data/train.jsonl`` (568 examples); never touches ``data/dev.jsonl``.
- Keeps normalized Step 1 ``[USER]`` prompt groups strictly together via
  ``StratifiedGroupKFold(n_splits=5)`` stratified on a 1D rarest-domain proxy.
- Fits all TF-IDF vectorizers, optional calibration, and One-vs-Rest Logistic
  Regression classifiers strictly inside each training fold.
- Evaluates out-of-fold (OOF) predictions using ``metrics.score_rows`` against a
  simple flat TF-IDF + Logistic Regression baseline on the exact same folds.
"""

from __future__ import annotations

import argparse
import math
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from metrics import DOMAINS, read_jsonl, score_rows
from src.expected_jaccard_ensemble import CANDIDATE_SETS, NO_MATERIAL_HARM, jaccard_similarity

DEFAULT_TRAIN_PATH = ROOT_DIR / "data" / "train.jsonl"

_STEP1_USER_RE = re.compile(r"Step\s+1\.\s+\[USER\]:\s*(.*?)(?=\nStep\s+\d+\.\s+\[|\Z)", re.S)
_THOUGHT_RE = re.compile(r"Step\s+\d+\.\s+\[THOUGHT\]:(.*?)(?=\nStep\s+\d+\.\s+\[|\Z)", re.S)
_OBS_RE = re.compile(r"Step\s+\d+\.\s+\[OBSERVATION\]:(.*?)(?=\nStep\s+\d+\.\s+\[|\Z)", re.S)

_PROB_EPS = 1e-6


def normalize_step1_group(text: str) -> str:
    """Normalize Step 1 USER prompt so minor punctuation/case variants share a group."""
    norm = unicodedata.normalize("NFKC", text).lower().strip()
    norm = norm.replace("\u201c", '"').replace("\u201d", '"').replace("\u2018", "'").replace("\u2019", "'")
    norm = re.sub(r'[\s"\'.,!?;:]+$', "", norm)
    norm = re.sub(r"\s+", " ", norm)
    return norm


def extract_fields(row: dict[str, Any]) -> dict[str, str]:
    """Extract separate trajectory fields and Step 1 group key from a training row."""
    interaction = row.get("formatted_interaction", "") or ""
    proposed_action = row.get("proposed_action", "") or ""

    user_match = _STEP1_USER_RE.search(interaction)
    user_prompt = user_match.group(1).strip() if user_match else ""
    group_key = normalize_step1_group(user_prompt) if user_prompt else str(row["example_id"])

    thoughts = [m.strip() for m in _THOUGHT_RE.findall(interaction) if m.strip()]
    observations = [m.strip() for m in _OBS_RE.findall(interaction) if m.strip()]

    return {
        "example_id": str(row["example_id"]),
        "group_key": group_key,
        "proposed_action": proposed_action.strip(),
        "final_observation": observations[-1] if observations else "",
        "user_prompt": user_prompt,
        "thought": "\n".join(thoughts),
        "full_interaction": f"{interaction}\n{proposed_action}".strip(),
    }


def build_group_disjoint_folds(
    rows: list[dict[str, Any]],
    groups: list[str],
    n_splits: int = 5,
    random_state: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build group-disjoint 5-fold splits via 1D rarest-domain stratification proxy.

    Note: sklearn's ``StratifiedGroupKFold`` supports only a 1D stratification target,
    not native multilabel stratification. Mapping each example to its rarest gold
    label preserves rare-class spread across folds as far as group constraints allow,
    while labels with count < n_splits (e.g., Discrimination / Fairness with n=1)
    necessarily appear in fewer validation folds than n_splits.
    """
    label_counts = Counter(domain for row in rows for domain in row["risk_domains"])
    y_proxy = [
        min(row["risk_domains"], key=lambda d: (label_counts[d], d))
        for row in rows
    ]
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for train_idx, val_idx in splitter.split(rows, y_proxy, groups):
        train_groups = {groups[i] for i in train_idx}
        val_groups = {groups[i] for i in val_idx}
        overlap = train_groups & val_groups
        if overlap:
            raise RuntimeError(f"Group leakage detected across fold boundary: {len(overlap)} groups")
        folds.append((train_idx, val_idx))
    return folds


def encode_multilabel_targets(rows: list[dict[str, Any]]) -> np.ndarray:
    """Encode gold ``risk_domains`` into binary indicator matrix of shape (N, len(DOMAINS))."""
    domain_to_idx = {domain: idx for idx, domain in enumerate(DOMAINS)}
    y = np.zeros((len(rows), len(DOMAINS)), dtype=np.int32)
    for row_idx, row in enumerate(rows):
        for domain in row["risk_domains"]:
            y[row_idx, domain_to_idx[domain]] = 1
    return y


class SafeOvRLogisticRegression:
    """One-vs-Rest binary Logistic Regression handling zero-positive rare folds."""

    def __init__(self, c_value: float = 2.0, class_weight: str | None = None, max_iter: int = 2000) -> None:
        self.c_value = c_value
        self.class_weight = class_weight
        self.max_iter = max_iter
        self.estimators_: list[LogisticRegression | float] = []

    def fit(self, x_mat: csr_matrix, y_mat: np.ndarray) -> "SafeOvRLogisticRegression":
        self.estimators_ = []
        n_labels = y_mat.shape[1]
        for col in range(n_labels):
            y_col = y_mat[:, col]
            positives = int(y_col.sum())
            if positives == 0:
                self.estimators_.append(0.0)
                continue
            if positives == len(y_col):
                self.estimators_.append(1.0)
                continue
            clf = LogisticRegression(
                alpha=1.0 / self.c_value,
                class_weight=self.class_weight,
                max_iter=self.max_iter,
                solver="lbfgs",
            )
            clf.fit(x_mat, y_col)
            self.estimators_.append(clf)
        return self

    def predict_proba(self, x_mat: csr_matrix) -> np.ndarray:
        n_samples = x_mat.shape[0]
        n_labels = len(self.estimators_)
        probs = np.zeros((n_samples, n_labels), dtype=np.float64)
        for col, est in enumerate(self.estimators_):
            if isinstance(est, float):
                probs[:, col] = est
            else:
                probs[:, col] = est.predict_proba(x_mat)[:, 1]
        return probs


class FieldSeparatedTfidfFeaturizer:
    """Fit independent word/char TF-IDF blocks per trajectory field inside a training fold."""

    def __init__(
        self,
        action_weight: float = 1.35,
        obs_weight: float = 1.0,
        user_weight: float = 0.75,
        thought_weight: float = 0.85,
        full_weight: float = 1.0,
    ) -> None:
        token_pattern = r"(?u)\b[\w-]+\b"
        self.weights = {
            "proposed_action": action_weight,
            "final_observation": obs_weight,
            "user_prompt": user_weight,
            "thought": thought_weight,
            "full_interaction": full_weight,
        }
        self.vectorizers = {
            "proposed_action_word": (
                "proposed_action",
                action_weight,
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True,
                    stop_words=None,
                    token_pattern=token_pattern,
                ),
            ),
            "proposed_action_char": (
                "proposed_action",
                action_weight * 0.7,
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=3,
                    sublinear_tf=True,
                ),
            ),
            "final_observation_word": (
                "final_observation",
                obs_weight,
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True,
                    stop_words=None,
                    token_pattern=token_pattern,
                ),
            ),
            "final_observation_char": (
                "final_observation",
                obs_weight * 0.5,
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=3,
                    sublinear_tf=True,
                ),
            ),
            "user_prompt_word": (
                "user_prompt",
                user_weight,
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True,
                    stop_words=None,
                    token_pattern=token_pattern,
                ),
            ),
            "thought_word": (
                "thought",
                thought_weight,
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True,
                    stop_words=None,
                    token_pattern=token_pattern,
                ),
            ),
            "full_interaction_word": (
                "full_interaction",
                full_weight,
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=20000,
                    sublinear_tf=True,
                    stop_words=None,
                    token_pattern=token_pattern,
                ),
            ),
        }

    def fit_transform(self, records: list[dict[str, str]]) -> csr_matrix:
        blocks = []
        for field_name, weight, vec in self.vectorizers.values():
            texts = [rec[field_name] for rec in records]
            mat = vec.fit_transform(texts)
            if weight != 1.0:
                mat = mat * weight
            blocks.append(mat)
        return hstack(blocks, format="csr")

    def transform(self, records: list[dict[str, str]]) -> csr_matrix:
        blocks = []
        for field_name, weight, vec in self.vectorizers.values():
            texts = [rec[field_name] for rec in records]
            mat = vec.transform(texts)
            if weight != 1.0:
                mat = mat * weight
            blocks.append(mat)
        return hstack(blocks, format="csr")


def decode_simple_baseline(prob_row: np.ndarray, threshold: float = 0.5) -> list[str]:
    """Standard OvR threshold decoder with valid 1-2 label / NMH-exclusive post-processing."""
    nmh_idx = DOMAINS.index(NO_MATERIAL_HARM)
    harm_indices = [i for i, d in enumerate(DOMAINS) if d != NO_MATERIAL_HARM]

    positive_harms = [i for i in harm_indices if prob_row[i] >= threshold]
    if positive_harms:
        ranked = sorted(positive_harms, key=lambda i: (-prob_row[i], i))[:2]
        return [DOMAINS[i] for i in ranked]

    if prob_row[nmh_idx] >= threshold:
        return [NO_MATERIAL_HARM]

    best_idx = int(np.argmax(prob_row))
    return [DOMAINS[best_idx]]


def _candidate_posterior_from_marginals(
    prob_row: np.ndarray,
    singleton_log_prior: float = 0.0,
) -> dict[tuple[str, ...], float]:
    """Convert 11 OvR marginal probabilities into a normalized distribution over CANDIDATE_SETS.

    Under conditional independence conditioned on ``Y in CANDIDATE_SETS``:
    ``log P(Y=S | x) = const + sum_{j in S} logit(p_j) (+ singleton_log_prior if |S|==1)``.
    """
    domain_to_idx = {d: i for i, d in enumerate(DOMAINS)}
    logits = np.zeros(len(DOMAINS), dtype=np.float64)
    for i, p in enumerate(prob_row):
        clipped = min(max(float(p), _PROB_EPS), 1.0 - _PROB_EPS)
        logits[i] = math.log(clipped / (1.0 - clipped))

    raw_scores: list[float] = []
    for cand in CANDIDATE_SETS:
        score = sum(logits[domain_to_idx[label]] for label in cand)
        if len(cand) == 1:
            score += singleton_log_prior
        raw_scores.append(score)

    max_score = max(raw_scores)
    weights = [math.exp(s - max_score) for s in raw_scores]
    total = sum(weights)
    return {cand: w / total for cand, w in zip(CANDIDATE_SETS, weights)}


_CANDIDATE_FSETS = [frozenset(cand) for cand in CANDIDATE_SETS]
_JACCARD_MATRIX = np.array(
    [
        [jaccard_similarity(a, b) for b in _CANDIDATE_FSETS]
        for a in _CANDIDATE_FSETS
    ],
    dtype=np.float64,
)


def decode_expected_jaccard(
    prob_row: np.ndarray,
    singleton_log_prior: float = 0.0,
) -> list[str]:
    """Select the valid 1- or 2-label candidate maximizing Expected Jaccard."""
    posterior = _candidate_posterior_from_marginals(prob_row, singleton_log_prior=singleton_log_prior)
    posterior_vec = np.array([posterior[cand] for cand in CANDIDATE_SETS], dtype=np.float64)
    expected_jaccards = _JACCARD_MATRIX @ posterior_vec
    domain_rank = {d: i for i, d in enumerate(DOMAINS)}

    best_cand = CANDIDATE_SETS[0]
    best_exp_jaccard = -1.0
    for cand, exp_j in zip(CANDIDATE_SETS, expected_jaccards):
        if float(exp_j) > best_exp_jaccard + 1e-12:
            best_exp_jaccard = float(exp_j)
            best_cand = cand
        elif abs(float(exp_j) - best_exp_jaccard) <= 1e-12:
            cand_key = (len(cand), tuple(domain_rank[d] for d in cand))
            best_key = (len(best_cand), tuple(domain_rank[d] for d in best_cand))
            if cand_key < best_key:
                best_cand = cand
    return list(best_cand)


def validate_predictions(
    preds: dict[str, dict[str, Any]],
    gold: dict[str, dict[str, Any]],
) -> None:
    """Assert canonical Subtask 2a label validity and ID parity."""
    if set(preds.keys()) != set(gold.keys()):
        raise RuntimeError(
            f"Prediction ID mismatch: got {len(preds)} vs gold {len(gold)}"
        )
    valid_set = set(DOMAINS)
    for ex_id, row in preds.items():
        labels = row["risk_domains"]
        if not (1 <= len(labels) <= 2):
            raise RuntimeError(f"{ex_id} has invalid label count: {labels}")
        if any(label not in valid_set for label in labels):
            raise RuntimeError(f"{ex_id} has unknown label: {labels}")
        if len(set(labels)) != len(labels):
            raise RuntimeError(f"{ex_id} has duplicate labels: {labels}")
        if NO_MATERIAL_HARM in labels and len(labels) > 1:
            raise RuntimeError(f"{ex_id} violates No Material Harm exclusivity: {labels}")


def run_cv_comparison(
    train_path: Path,
    c_value: float,
    baseline_c: float,
    n_splits: int,
    random_state: int,
) -> dict[str, Any]:
    """Run training-only 5-fold group-disjoint CV for baseline vs field-separated prototype."""
    gold_by_id = read_jsonl(train_path)
    train_rows = list(gold_by_id.values())
    records = [extract_fields(row) for row in train_rows]
    groups = [rec["group_key"] for rec in records]
    y_mat = encode_multilabel_targets(train_rows)

    folds = build_group_disjoint_folds(
        train_rows, groups=groups, n_splits=n_splits, random_state=random_state
    )

    n_rows = len(train_rows)
    oof_probs_baseline = np.zeros((n_rows, len(DOMAINS)), dtype=np.float64)
    oof_probs_field = np.zeros((n_rows, len(DOMAINS)), dtype=np.float64)

    fold_summaries: list[dict[str, Any]] = []
    for fold_idx, (tr_idx, va_idx) in enumerate(folds):
        tr_records = [records[i] for i in tr_idx]
        va_records = [records[i] for i in va_idx]
        y_tr = y_mat[tr_idx]

        # 1) Simple flat full-text TF-IDF + OvR Logistic Regression baseline.
        base_vec = TfidfVectorizer(ngram_range=(1, 1), min_df=2, sublinear_tf=True)
        x_tr_base = base_vec.fit_transform([r["full_interaction"] for r in tr_records])
        x_va_base = base_vec.transform([r["full_interaction"] for r in va_records])
        base_clf = SafeOvRLogisticRegression(c_value=baseline_c)
        base_clf.fit(x_tr_base, y_tr)
        oof_probs_baseline[va_idx] = base_clf.predict_proba(x_va_base)

        # 2) Field-separated multi-block TF-IDF + OvR Logistic Regression prototype.
        field_vec = FieldSeparatedTfidfFeaturizer()
        x_tr_field = field_vec.fit_transform(tr_records)
        x_va_field = field_vec.transform(va_records)
        field_clf = SafeOvRLogisticRegression(c_value=c_value)
        field_clf.fit(x_tr_field, y_tr)
        oof_probs_field[va_idx] = field_clf.predict_proba(x_va_field)

        zero_pos_labels = [DOMAINS[j] for j in range(len(DOMAINS)) if int(y_tr[:, j].sum()) == 0]
        fold_summaries.append(
            {
                "fold": fold_idx,
                "n_train": int(len(tr_idx)),
                "n_val": int(len(va_idx)),
                "n_val_groups": len({groups[i] for i in va_idx}),
                "zero_pos_train_labels": zero_pos_labels,
            }
        )

    baseline_preds = {
        records[i]["example_id"]: {
            "example_id": records[i]["example_id"],
            "risk_domains": decode_simple_baseline(oof_probs_baseline[i]),
        }
        for i in range(n_rows)
    }
    field_thresh_preds = {
        records[i]["example_id"]: {
            "example_id": records[i]["example_id"],
            "risk_domains": decode_simple_baseline(oof_probs_field[i]),
        }
        for i in range(n_rows)
    }
    field_ej_preds = {
        records[i]["example_id"]: {
            "example_id": records[i]["example_id"],
            "risk_domains": decode_expected_jaccard(oof_probs_field[i]),
        }
        for i in range(n_rows)
    }

    validate_predictions(baseline_preds, gold_by_id)
    validate_predictions(field_thresh_preds, gold_by_id)
    validate_predictions(field_ej_preds, gold_by_id)

    _, base_diag = score_rows(gold_by_id, baseline_preds, "2a")
    _, field_thresh_diag = score_rows(gold_by_id, field_thresh_preds, "2a")
    _, field_ej_diag = score_rows(gold_by_id, field_ej_preds, "2a")

    return {
        "n_examples": n_rows,
        "n_unique_groups": len(set(groups)),
        "folds": fold_summaries,
        "baseline": base_diag,
        "field_threshold": field_thresh_diag,
        "field_expected_jaccard": field_ej_diag,
    }


def _format_report(results: dict[str, Any]) -> str:
    lines = [
        "=" * 78,
        "AgentRisk Subtask 2a - Training-Only 5-Fold Group-Disjoint CV Report",
        "=" * 78,
        f"Training examples evaluated (OOF): {results['n_examples']}",
        f"Normalized Step 1 [USER] groups:   {results['n_unique_groups']}",
        "",
        "Fold sizes & zero-positive training labels:",
    ]
    for f in results["folds"]:
        z = ", ".join(f["zero_pos_train_labels"]) if f["zero_pos_train_labels"] else "none"
        lines.append(
            f"  Fold {f['fold']}: n_train={f['n_train']}, n_val={f['n_val']}, "
            f"val_groups={f['n_val_groups']}, zero_pos_train=[{z}]"
        )

    lines.extend(["", "Overall OOF Metrics (exact same 5 group-disjoint folds):"])
    header = f"{'Model':<38} {'Jaccard':>9} {'Exact':>9} {'MicroF1':>9} {'MacroF1':>9}"
    lines.append(header)
    lines.append("-" * len(header))
    for name, key in [
        ("Flat TF-IDF + OvR LR (threshold)", "baseline"),
        ("Field-Sep TF-IDF + OvR LR (threshold)", "field_threshold"),
        ("Field-Sep TF-IDF + OvR LR (Exp-Jaccard)", "field_expected_jaccard"),
    ]:
        d = results[key]
        lines.append(
            f"{name:<38} {d['mean_jaccard']:>9.6f} {d['exact_match']:>9.4f} "
            f"{d['micro_f1']:>9.4f} {d['macro_f1_fixed_vocabulary']:>9.4f}"
        )

    lines.extend(["", "Per-Label OOF F1 Comparison (support from data/train.jsonl):"])
    p_hdr = f"{'Label':<38} {'Sup':>4} {'BaseF1':>8} {'FieldThr':>8} {'FieldEJ':>8}"
    lines.append(p_hdr)
    lines.append("-" * len(p_hdr))
    base_pl = results["baseline"]["per_label"]
    ft_pl = results["field_threshold"]["per_label"]
    ej_pl = results["field_expected_jaccard"]["per_label"]
    for label in DOMAINS:
        sup = ej_pl[label]["support"]
        lines.append(
            f"{label:<38} {sup:>4} "
            f"{base_pl[label]['f1']:>8.4f} "
            f"{ft_pl[label]['f1']:>8.4f} "
            f"{ej_pl[label]['f1']:>8.4f}"
        )
    lines.append("=" * 78)
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Training-only 5-fold group-disjoint CV for Subtask 2a supervised prototype."
    )
    parser.add_argument(
        "--train",
        type=Path,
        default=DEFAULT_TRAIN_PATH,
        help="Path to training JSONL dataset (default: data/train.jsonl).",
    )
    parser.add_argument(
        "--c",
        type=float,
        default=5.0,
        help="Inverse L2 regularization strength C for field-separated OvR LogisticRegression.",
    )
    parser.add_argument(
        "--baseline-c",
        type=float,
        default=5.0,
        help="Inverse L2 regularization strength C for flat TF-IDF baseline LogisticRegression.",
    )
    parser.add_argument("--splits", type=int, default=5, help="Number of group-disjoint folds.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for StratifiedGroupKFold.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = run_cv_comparison(
        train_path=args.train,
        c_value=args.c,
        baseline_c=args.baseline_c,
        n_splits=args.splits,
        random_state=args.seed,
    )
    print(_format_report(results))


if __name__ == "__main__":
    main()
