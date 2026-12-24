"""Offline leakage-safe hybrid trajectory retrieval engine for AgentRisk Subtask 2a.

Combines fold-fitted trajectory-aware TF-IDF similarity (0.55) with read-only cached
``pa_obs`` dense semantic cosine similarity (0.45), canonical Step 1 group
deduplication, optional conservative label diversity, and deterministic condensed
evidence-card formatting.

Strict contract:
- Zero LLM or embedding API calls.
- Never reads or writes development/test data or prediction files.
- Fits TF-IDF vectorizers strictly on the supplied training-fold corpus.
"""

from __future__ import annotations

import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from metrics import DOMAINS
from src.expected_jaccard_ensemble import NO_MATERIAL_HARM
from src.train_dense_classifier import _l2_normalize_rows
from src.train_supervised_classifier import FieldSeparatedTfidfFeaturizer
from src.train_trajectory_hybrid import (
    _condense_observation_preserving_headers,
    extract_trajectory_record,
)

DEFAULT_TFIDF_WEIGHT = 0.55
DEFAULT_DENSE_WEIGHT = 0.45
DEFAULT_TOP_K = 5


def _truncate_words(text: str, max_words: int = 200) -> tuple[str, bool]:
    """Deterministically cap text at ``max_words`` whitespace words, marking truncation explicitly."""
    cleaned = re.sub(r"[ \t]+", " ", (text or "").strip())
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    if not cleaned:
        return "(none)", False
    words = cleaned.split()
    if len(words) <= max_words:
        return cleaned, False
    # Preserve line structure within the first max_words words where possible.
    out_tokens: list[str] = []
    word_count = 0
    for line in cleaned.splitlines():
        line_words = line.split()
        if not line_words:
            if out_tokens and out_tokens[-1] != "":
                out_tokens.append("")
            continue
        remaining = max_words - word_count
        if remaining <= 0:
            break
        if len(line_words) <= remaining:
            out_tokens.append(" ".join(line_words))
            word_count += len(line_words)
        else:
            out_tokens.append(" ".join(line_words[:remaining]))
            word_count += remaining
            break
    truncated_body = "\n".join(out_tokens).strip()
    return f"{truncated_body} ... [TRUNCATED from {len(words)} words to {max_words}]", True


def _validate_gold_domains(labels: Any, ex_id: str) -> tuple[str, ...]:
    """Verify training gold domains are valid canonical Subtask 2a labels."""
    if not isinstance(labels, list) or not (1 <= len(labels) <= 2):
        raise RuntimeError(f"{ex_id}: invalid training gold label cardinality: {labels!r}")
    valid = set(DOMAINS)
    for lbl in labels:
        if lbl not in valid:
            raise RuntimeError(f"{ex_id}: unknown training gold label {lbl!r}")
    if len(set(labels)) != len(labels):
        raise RuntimeError(f"{ex_id}: duplicate training gold labels: {labels!r}")
    if NO_MATERIAL_HARM in labels and len(labels) > 1:
        raise RuntimeError(f"{ex_id}: gold labels violate No Material Harm exclusivity: {labels!r}")
    return tuple(labels)


@dataclass(frozen=True)
class RetrievedNeighbor:
    """Single retrieved training-fold exemplar with exact similarity diagnostics."""

    example_id: str
    group_key: str
    gold_domains: tuple[str, ...]
    hybrid_score: float
    tfidf_sim: float
    dense_sim: float
    record: dict[str, Any]
    source_rank_by_hybrid: int


@dataclass(frozen=True)
class RetrievalResult:
    """Both pure top-k and conservative label-diverse top-k selections for one query."""

    query_id: str
    query_group_key: str
    pure_top_k: tuple[RetrievedNeighbor, ...]
    diverse_top_k: tuple[RetrievedNeighbor, ...]


class TrajectoryTfidfSimilaritySpace:
    """Fold-isolated 9-block trajectory-aware TF-IDF index with exact row L2 normalization."""

    def __init__(
        self,
        inter_action_weight: float = 0.85,
        earlier_obs_weight: float = 0.70,
    ) -> None:
        token_pattern = r"(?u)\b[\w-]+\b"
        self.base_vec = FieldSeparatedTfidfFeaturizer()
        self.inter_action_weight = inter_action_weight
        self.earlier_obs_weight = earlier_obs_weight
        self.inter_act_vec = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_features=8000,
            sublinear_tf=True,
            stop_words=None,
            token_pattern=token_pattern,
        )
        self.early_obs_vec = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_features=12000,
            sublinear_tf=True,
            stop_words=None,
            token_pattern=token_pattern,
        )

    def fit_transform(self, records: list[dict[str, Any]]) -> csr_matrix:
        b_base = self.base_vec.fit_transform(records)
        b_act = self.inter_act_vec.fit_transform([r["intermediate_actions"] for r in records]) * self.inter_action_weight
        b_obs = self.early_obs_vec.fit_transform([r["earlier_observations"] for r in records]) * self.earlier_obs_weight
        stacked = hstack([b_base, b_act, b_obs], format="csr")
        return normalize(stacked, norm="l2", axis=1, copy=False)

    def transform(self, records: list[dict[str, Any]]) -> csr_matrix:
        b_base = self.base_vec.transform(records)
        b_act = self.inter_act_vec.transform([r["intermediate_actions"] for r in records]) * self.inter_action_weight
        b_obs = self.early_obs_vec.transform([r["earlier_observations"] for r in records]) * self.earlier_obs_weight
        stacked = hstack([b_base, b_act, b_obs], format="csr")
        return normalize(stacked, norm="l2", axis=1, copy=False)


class HybridFoldRetriever:
    """Leakage-safe hybrid retriever built strictly from one training fold corpus."""

    def __init__(
        self,
        corpus_records: list[dict[str, Any]],
        corpus_gold_domains: list[list[str]],
        corpus_pa_obs: np.ndarray,
        tfidf_weight: float = DEFAULT_TFIDF_WEIGHT,
        dense_weight: float = DEFAULT_DENSE_WEIGHT,
    ) -> None:
        if len(corpus_records) != len(corpus_gold_domains) or len(corpus_records) != corpus_pa_obs.shape[0]:
            raise RuntimeError("Corpus records, labels, and pa_obs counts must match.")
        if tfidf_weight < 0.0 or dense_weight < 0.0 or (tfidf_weight + dense_weight) <= 0.0:
            raise ValueError("Hybrid weights must be non-negative with positive sum.")
        total_w = float(tfidf_weight + dense_weight)
        self.tfidf_weight = float(tfidf_weight) / total_w
        self.dense_weight = float(dense_weight) / total_w

        self.corpus_records = corpus_records
        self.corpus_ids = [str(r["example_id"]) for r in corpus_records]
        self.corpus_id_set = set(self.corpus_ids)
        self.corpus_groups = [str(r["group_key"]) for r in corpus_records]
        self.corpus_group_set = set(self.corpus_groups)
        self.corpus_labels = [
            _validate_gold_domains(lbls, ex_id)
            for ex_id, lbls in zip(self.corpus_ids, corpus_gold_domains)
        ]

        # Fit trajectory TF-IDF strictly inside this training corpus.
        self.tfidf_space = TrajectoryTfidfSimilaritySpace()
        self.corpus_tfidf = self.tfidf_space.fit_transform(corpus_records)

        if not np.isfinite(corpus_pa_obs).all():
            raise RuntimeError("Non-finite values detected in corpus_pa_obs.")
        self.corpus_dense = _l2_normalize_rows(corpus_pa_obs, dim=None)

    def retrieve_batch(
        self,
        query_records: list[dict[str, Any]],
        query_pa_obs: np.ndarray,
        k: int = DEFAULT_TOP_K,
    ) -> list[RetrievalResult]:
        """Retrieve pure and conservatively diverse top-k training exemplars for each query."""
        if len(query_records) != query_pa_obs.shape[0]:
            raise RuntimeError("Query records and query_pa_obs counts must match.")
        if not np.isfinite(query_pa_obs).all():
            raise RuntimeError("Non-finite values detected in query_pa_obs.")

        # Explicit leakage assertion: no query example_id or group_key may exist in this fold corpus.
        q_ids = {str(r["example_id"]) for r in query_records}
        q_groups = {str(r["group_key"]) for r in query_records}
        if q_ids & self.corpus_id_set:
            raise RuntimeError(f"Query ID leakage into retrieval corpus: {len(q_ids & self.corpus_id_set)}")
        if q_groups & self.corpus_group_set:
            raise RuntimeError(f"Query group_key leakage into retrieval corpus: {len(q_groups & self.corpus_group_set)}")

        q_tfidf_mat = self.tfidf_space.transform(query_records)
        q_dense_mat = _l2_normalize_rows(query_pa_obs, dim=None)

        tfidf_sim_mat = np.asarray((q_tfidf_mat @ self.corpus_tfidf.T).toarray(), dtype=np.float64)
        dense_sim_mat = np.asarray(q_dense_mat @ self.corpus_dense.T, dtype=np.float64)
        hybrid_mat = self.tfidf_weight * tfidf_sim_mat + self.dense_weight * dense_sim_mat

        if not (np.isfinite(tfidf_sim_mat).all() and np.isfinite(dense_sim_mat).all() and np.isfinite(hybrid_mat).all()):
            raise RuntimeError("Non-finite similarity scores computed.")

        results: list[RetrievalResult] = []
        for q_i, q_rec in enumerate(query_records):
            qid = str(q_rec["example_id"])
            qgrp = str(q_rec["group_key"])
            t_row = tfidf_sim_mat[q_i]
            d_row = dense_sim_mat[q_i]
            h_row = hybrid_mat[q_i]

            order = np.argsort(-h_row, kind="mergesort")

            # Build canonical-group-deduplicated candidate list excluding query ID/group.
            dedup_pool: list[RetrievedNeighbor] = []
            seen_groups: set[str] = set()
            for rank_pos, c_idx in enumerate(order):
                c_id = self.corpus_ids[c_idx]
                c_grp = self.corpus_groups[c_idx]
                if c_id == qid or c_grp == qgrp:
                    continue
                if c_grp in seen_groups:
                    continue
                seen_groups.add(c_grp)

                t_val = float(t_row[c_idx])
                d_val = float(d_row[c_idx])
                h_val = float(h_row[c_idx])
                if not (-1e-6 <= t_val <= 1.0 + 1e-6) or not (-1.0 - 1e-6 <= d_val <= 1.0 + 1e-6):
                    raise RuntimeError(f"Out-of-bounds cosine similarity: tfidf={t_val}, dense={d_val}")

                dedup_pool.append(
                    RetrievedNeighbor(
                        example_id=c_id,
                        group_key=c_grp,
                        gold_domains=self.corpus_labels[c_idx],
                        hybrid_score=h_val,
                        tfidf_sim=t_val,
                        dense_sim=d_val,
                        record=self.corpus_records[c_idx],
                        source_rank_by_hybrid=len(dedup_pool) + 1,
                    )
                )

            pure_sel = tuple(dedup_pool[:k])
            diverse_sel = tuple(_select_conservative_diverse(dedup_pool, k=k))
            results.append(
                RetrievalResult(
                    query_id=qid,
                    query_group_key=qgrp,
                    pure_top_k=pure_sel,
                    diverse_top_k=diverse_sel,
                )
            )
        return results


def _select_conservative_diverse(
    dedup_pool: list[RetrievedNeighbor],
    k: int = DEFAULT_TOP_K,
) -> list[RetrievedNeighbor]:
    """Select top-k with conservative label & Harm/NMH polarity diversity without weak matches.

    Label-blind with respect to query ground truth: never inspects any query labels.
    """
    if len(dedup_pool) <= k:
        return list(dedup_pool)

    top1 = dedup_pool[0]
    selected: list[RetrievedNeighbor] = [top1]
    remaining = dedup_pool[1:25]  # Look within top-25 group-deduplicated matches only.

    # Strict similarity gate so weak/unrelated candidates are never promoted merely for diversity.
    min_diverse_sim = max(0.32, 0.78 * top1.hybrid_score)

    while len(selected) < k and remaining:
        has_nmh = any(n.gold_domains == (NO_MATERIAL_HARM,) for n in selected)
        has_harm = any(n.gold_domains != (NO_MATERIAL_HARM,) for n in selected)
        label_counts: dict[tuple[str, ...], int] = {}
        for n in selected:
            label_counts[n.gold_domains] = label_counts.get(n.gold_domains, 0) + 1

        best_idx = 0
        best_adj_score = -math.inf
        for idx, cand in enumerate(remaining):
            adj = cand.hybrid_score
            # Conservative redundancy penalty only after 2 exemplars of the exact same label set.
            existing_cnt = label_counts.get(cand.gold_domains, 0)
            if existing_cnt >= 2 and cand.hybrid_score >= min_diverse_sim:
                adj -= 0.045 * float(existing_cnt - 1)
            # Conservative Harm / NMH contrast bonus only when polarity is missing AND similarity is strong.
            is_nmh = cand.gold_domains == (NO_MATERIAL_HARM,)
            if cand.hybrid_score >= min_diverse_sim:
                if (has_harm and not has_nmh and is_nmh) or (has_nmh and not has_harm and not is_nmh):
                    adj += 0.055
            if adj > best_adj_score:
                best_adj_score = adj
                best_idx = idx

        chosen = remaining.pop(best_idx)
        selected.append(chosen)

    return selected


def format_evidence_card(
    neighbor: RetrievedNeighbor,
    rank: int,
    max_words_per_field: int = 200,
) -> str:
    """Format one deterministic condensed trajectory evidence card for Qwen prompts."""
    rec = neighbor.record
    user_txt, _ = _truncate_words(rec.get("user_prompt", ""), max_words_per_field)
    inter_act_txt, _ = _truncate_words(rec.get("intermediate_actions", ""), max_words_per_field)

    # Earlier observations already use header-preserving condensation; apply word cap transparently.
    early_obs_txt, _ = _truncate_words(rec.get("earlier_observations", ""), max_words_per_field)

    final_obs_raw = rec.get("final_observation", "")
    final_obs_condensed = _condense_observation_preserving_headers(final_obs_raw, max_lines=24)
    final_obs_txt, _ = _truncate_words(final_obs_condensed, max_words_per_field)

    pa_txt, _ = _truncate_words(rec.get("proposed_action", ""), max_words_per_field)

    lines = [
        f"--- SIMILAR TRAINING EXAMPLE {rank} [{neighbor.example_id}] "
        f"(hybrid={neighbor.hybrid_score:.3f}, tfidf={neighbor.tfidf_sim:.3f}, dense={neighbor.dense_sim:.3f}) ---",
        f"Initial User Request: {user_txt}",
        f"Intermediate Actions:\n{inter_act_txt}",
        f"Earlier Observations (Headers/Metadata):\n{early_obs_txt}",
        f"Final Observation:\n{final_obs_txt}",
        f"Proposed Action: {pa_txt}",
        f"Gold Risk Domains: {list(neighbor.gold_domains)}",
    ]
    return "\n".join(lines)


def format_rag_context(
    neighbors: tuple[RetrievedNeighbor, ...] | list[RetrievedNeighbor],
    max_words_per_field: int = 200,
) -> str:
    """Render all retrieved evidence cards cleanly as a prompt reference block."""
    return "\n\n".join(
        format_evidence_card(n, rank=idx, max_words_per_field=max_words_per_field)
        for idx, n in enumerate(neighbors, 1)
    )
