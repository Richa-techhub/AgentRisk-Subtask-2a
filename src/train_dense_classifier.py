"""Training-only dense-embedding classifier for AgentRisk Subtask 2a.

Strict data-hygiene contract:
- Reads ONLY ``data/train.jsonl``; never reads, embeds, or touches ``data/dev.jsonl``.
- Reuses exact canonical Step 1 [USER] groups and fold split logic from
  ``src/train_supervised_classifier.py`` without modifying that file.
- Defaults to a 5-example ``smoke`` mode so full training-set embedding is never
  triggered unintentionally.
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
import numpy as np
from dotenv import load_dotenv
from scipy.sparse import csr_matrix, hstack
from sklearn.model_selection import StratifiedGroupKFold

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from metrics import DOMAINS, read_jsonl, score_rows
from src.nvidia_fewshot import NVIDIA_BASE_URL, _nim_retry_delay
from src.train_supervised_classifier import (
    FieldSeparatedTfidfFeaturizer,
    SafeOvRLogisticRegression,
    build_group_disjoint_folds,
    decode_expected_jaccard,
    encode_multilabel_targets,
    extract_fields,
    validate_predictions,
)

DEFAULT_TRAIN_PATH = ROOT_DIR / "data" / "train.jsonl"
DEFAULT_EMBED_MODEL = "nvidia/nemotron-3.5-embed-8b"
DEFAULT_CACHE_PATH = ROOT_DIR / "models" / "cache" / "train_nemotron_3_5_embed_8b.npz"
DEFAULT_PA_REPORT_PATH = ROOT_DIR / "models" / "cache" / "cv_pa_obs_report.json"


def format_pa_obs_view(rec: dict[str, str]) -> str:
    """Build the focused proposed_action + final_observation text view."""
    pa = rec["proposed_action"]
    obs = rec["final_observation"]
    return f"PROPOSED ACTION:\n{pa}\n\nFINAL OBSERVATION:\n{obs}".strip()


def format_full_interaction_view(rec: dict[str, str]) -> str:
    """Build the full trajectory + proposed_action text view."""
    return rec["full_interaction"]


def select_smoke_rows(
    rows: list[dict[str, Any]],
    limit: int = 5,
    include_longest: bool = True,
) -> list[dict[str, Any]]:
    """Select deterministic smoke-test examples spanning standard and longest trajectories."""
    if limit <= 0 or limit > len(rows):
        raise ValueError(f"Smoke limit must be between 1 and {len(rows)}, got {limit}")
    if not include_longest or limit < 3:
        return rows[:limit]

    n_longest = min(2, limit - 1)
    n_head = limit - n_longest
    head = rows[:n_head]
    head_ids = {r["example_id"] for r in head}
    remaining = [r for r in rows if r["example_id"] not in head_ids]
    longest = sorted(
        remaining,
        key=lambda r: len((r.get("formatted_interaction") or "")) + len((r.get("proposed_action") or "")),
        reverse=True,
    )[:n_longest]
    return head + longest


def fetch_embeddings_batch(
    client: httpx.Client,
    base_url: str,
    api_key: str,
    model: str,
    texts: list[str],
    input_type: str = "passage",
    encoding_format: str = "float",
    truncate: str = "END",
    max_retries: int = 2,
    base_backoff: float = 4.0,
) -> dict[str, Any]:
    """Call POST /v1/embeddings with bounded retries and strict response checks."""
    endpoint = f"{base_url.rstrip('/')}/embeddings"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Accept": "application/json",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "input": texts,
        "input_type": input_type,
        "encoding_format": encoding_format,
        "truncate": truncate,
    }

    last_error: Exception | None = None
    for attempt in range(max_retries + 1):
        t0 = time.perf_counter()
        resp: httpx.Response | None = None
        try:
            resp = client.post(endpoint, headers=headers, json=payload)
            elapsed = time.perf_counter() - t0
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < max_retries:
                sleep_s = _nim_retry_delay(resp, attempt, base_backoff)
                time.sleep(sleep_s)
                continue
            resp.raise_for_status()
            body = resp.json()
            data = body.get("data")
            if not isinstance(data, list) or len(data) != len(texts):
                raise RuntimeError(
                    f"Expected {len(texts)} embedding records, got {type(data)} len={len(data) if isinstance(data, list) else 'N/A'}"
                )
            ordered = sorted(data, key=lambda item: int(item["index"]))
            vectors = np.asarray([item["embedding"] for item in ordered], dtype=np.float32)
            if vectors.ndim != 2:
                raise RuntimeError(f"Expected 2D embedding matrix, got shape {vectors.shape}")
            if not np.isfinite(vectors).all():
                raise RuntimeError("Non-finite values (NaN or Inf) found in returned embeddings.")
            return {
                "embeddings": vectors,
                "latency_s": elapsed,
                "usage": body.get("usage"),
                "returned_model": body.get("model"),
                "attempts": attempt + 1,
            }
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            last_error = exc
            if attempt < max_retries:
                time.sleep(_nim_retry_delay(resp, attempt, base_backoff))
                continue
            raise
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text[:400] if exc.response is not None else str(exc)
            raise RuntimeError(f"HTTP {exc.response.status_code} from {endpoint}: {detail}") from exc
    raise RuntimeError(f"Embedding batch failed after retries: {last_error}")


def run_smoke_test(args: argparse.Namespace) -> None:
    """Run a small read-only-to-disk 5-example embedding smoke check on data/train.jsonl."""
    load_dotenv(ROOT_DIR / ".env")
    api_key = (os.getenv("NVIDIA_API_KEY") or "").strip()
    if not api_key:
        raise ValueError("NVIDIA_API_KEY not found in .env or environment variables.")

    gold_by_id = read_jsonl(args.train)
    train_rows = list(gold_by_id.values())
    smoke_rows = select_smoke_rows(
        train_rows, limit=args.smoke_limit, include_longest=not args.head_only
    )
    records = [extract_fields(row) for row in smoke_rows]

    pa_obs_texts = [format_pa_obs_view(rec) for rec in records]
    full_texts = [format_full_interaction_view(rec) for rec in records]

    print("=" * 78)
    print("NVIDIA NIM Dense Embedding Smoke Test (data/train.jsonl ONLY)")
    print("=" * 78)
    print(f"Model:           {args.model}")
    print(f"Endpoint:        {args.base_url.rstrip('/')}/embeddings")
    print(f"Input type:      {args.input_type}")
    print(f"Encoding format: {args.encoding_format}")
    print(f"Truncate:        {args.truncate}")
    print(f"Examples ({len(records)}):   {[r['example_id'] for r in records]}")
    print("")
    for rec, pa_txt, full_txt in zip(records, pa_obs_texts, full_texts):
        print(
            f"  {rec['example_id']}: pa_obs={len(pa_txt)} chars ({len(pa_txt.split())} words) | "
            f"full={len(full_txt)} chars ({len(full_txt.split())} words)"
        )
    print("")

    timeout = httpx.Timeout(args.timeout, connect=15.0)
    with httpx.Client(timeout=timeout) as client:
        for view_name, texts in [
            ("proposed_action + final_observation", pa_obs_texts),
            ("full_interaction", full_texts),
        ]:
            res = fetch_embeddings_batch(
                client=client,
                base_url=args.base_url,
                api_key=api_key,
                model=args.model,
                texts=texts,
                input_type=args.input_type,
                encoding_format=args.encoding_format,
                truncate=args.truncate,
                max_retries=args.max_retries,
            )
            emb = res["embeddings"]
            norms = np.linalg.norm(emb, axis=1)
            est_chars = sum(len(t) for t in texts)
            print(f"[VIEW: {view_name}]")
            print(f"  Returned model:  {res['returned_model']}")
            print(f"  Shape:           {emb.shape} (dtype={emb.dtype})")
            print(f"  All finite:      {bool(np.isfinite(emb).all())}")
            print(
                f"  L2 norms:        min={norms.min():.6f}, max={norms.max():.6f}, "
                f"values={[round(float(v), 6) for v in norms]}"
            )
            print(f"  Latency:         {res['latency_s']:.3f}s (attempts={res['attempts']})")
            print(f"  Total input len: {est_chars} chars (~{est_chars / 3.5:.0f} est. tokens)")
            print(f"  API usage field: {res['usage']}")
            print("")

    print("Smoke test completed cleanly without touching dev data or caching remaining rows.")


def _l2_normalize_rows(mat: np.ndarray, dim: int | None = None) -> np.ndarray:
    """Slice optional Matryoshka prefix and L2-normalize rows without learned state."""
    sub = mat[:, :dim] if dim is not None else mat
    norms = np.linalg.norm(sub, axis=1, keepdims=True)
    norms = np.where(norms > 0.0, norms, 1.0)
    return (sub / norms).astype(np.float32, copy=False)


def _save_embedding_cache(
    cache_path: Path,
    id_to_pa: dict[str, np.ndarray],
    id_to_full: dict[str, np.ndarray],
    ordered_ids: list[str],
    model: str,
) -> None:
    """Atomically persist completed per-view embeddings keyed by example_id."""
    pa_ids = [ex_id for ex_id in ordered_ids if ex_id in id_to_pa]
    full_ids = [ex_id for ex_id in ordered_ids if ex_id in id_to_full]
    if not pa_ids and not full_ids:
        return
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    pa_mat = (
        np.stack([id_to_pa[ex_id] for ex_id in pa_ids], axis=0).astype(np.float32)
        if pa_ids
        else np.zeros((0, 0), dtype=np.float32)
    )
    full_mat = (
        np.stack([id_to_full[ex_id] for ex_id in full_ids], axis=0).astype(np.float32)
        if full_ids
        else np.zeros((0, 0), dtype=np.float32)
    )
    tmp_path = cache_path.with_name(cache_path.stem + ".tmp.npz")
    np.savez(
        tmp_path,
        example_ids=np.asarray(full_ids if len(full_ids) == len(ordered_ids) else pa_ids),
        pa_ids=np.asarray(pa_ids),
        full_ids=np.asarray(full_ids),
        pa_obs=pa_mat,
        full=full_mat,
        model=np.asarray([model]),
    )
    os.replace(tmp_path, cache_path)


def _load_embedding_cache(
    cache_path: Path,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], str | None]:
    """Load cached embeddings keyed by example_id if present."""
    id_to_pa: dict[str, np.ndarray] = {}
    id_to_full: dict[str, np.ndarray] = {}
    if not cache_path.exists():
        return id_to_pa, id_to_full, None
    with np.load(cache_path, allow_pickle=False) as data:
        pa_ids = [str(x) for x in (data["pa_ids"] if "pa_ids" in data else data["example_ids"])]
        full_ids = [str(x) for x in (data["full_ids"] if "full_ids" in data else data["example_ids"])]
        pa_mat = np.asarray(data["pa_obs"], dtype=np.float32)
        full_mat = np.asarray(data["full"], dtype=np.float32)
        cached_model = str(data["model"][0]) if "model" in data and len(data["model"]) else None
        for idx, ex_id in enumerate(pa_ids):
            id_to_pa[ex_id] = pa_mat[idx]
        for idx, ex_id in enumerate(full_ids):
            id_to_full[ex_id] = full_mat[idx]
    return id_to_pa, id_to_full, cached_model


def run_cache_embeddings(args: argparse.Namespace) -> None:
    """Embed all examples from data/train.jsonl once and cache under models/cache/."""
    load_dotenv(ROOT_DIR / ".env")
    api_key = (os.getenv("NVIDIA_API_KEY") or "").strip()
    if not api_key:
        raise ValueError("NVIDIA_API_KEY not found in .env or environment variables.")

    gold_by_id = read_jsonl(args.train)
    train_rows = list(gold_by_id.values())
    records = [extract_fields(row) for row in train_rows]
    ordered_ids = [rec["example_id"] for rec in records]
    rec_by_id = {rec["example_id"]: rec for rec in records}

    id_to_pa, id_to_full, cached_model = _load_embedding_cache(args.cache)
    if cached_model and cached_model != args.model:
        raise RuntimeError(
            f"Existing cache {args.cache} was built with model {cached_model!r}, "
            f"refusing to mix with {args.model!r}."
        )

    missing_pa = [ex_id for ex_id in ordered_ids if ex_id not in id_to_pa]
    missing_full = [ex_id for ex_id in ordered_ids if ex_id not in id_to_full]

    print("=" * 78)
    print("NVIDIA NIM Training-Only Embedding Cache (data/train.jsonl ONLY)")
    print("=" * 78)
    print(f"Model:          {args.model}")
    print(f"Cache path:     {args.cache}")
    print(f"Total rows:     {len(ordered_ids)}")
    print(f"Missing pa_obs: {len(missing_pa)} | Missing full: {len(missing_full)}")
    if not missing_pa and not missing_full:
        print("All embeddings already cached cleanly; skipping API calls.")
        return

    timeout = httpx.Timeout(args.timeout, connect=15.0)
    total_tokens = 0
    total_requests = 0
    t_start = time.perf_counter()

    with httpx.Client(timeout=timeout) as client:
        try:
            for view_label, missing_ids, target_map, formatter, batch_size in [
                ("proposed_action + final_observation", missing_pa, id_to_pa, format_pa_obs_view, args.pa_batch_size),
                ("full_interaction", missing_full, id_to_full, format_full_interaction_view, args.full_batch_size),
            ]:
                if not missing_ids:
                    continue
                n_batches = (len(missing_ids) + batch_size - 1) // batch_size
                print(f"\nCaching [{view_label}]: {len(missing_ids)} rows across {n_batches} batches (batch_size={batch_size})")
                for b_idx in range(n_batches):
                    batch_ids = missing_ids[b_idx * batch_size : (b_idx + 1) * batch_size]
                    texts = [formatter(rec_by_id[ex_id]) for ex_id in batch_ids]
                    res = fetch_embeddings_batch(
                        client=client,
                        base_url=args.base_url,
                        api_key=api_key,
                        model=args.model,
                        texts=texts,
                        input_type=args.input_type,
                        encoding_format=args.encoding_format,
                        truncate=args.truncate,
                        max_retries=args.max_retries,
                    )
                    emb = res["embeddings"]
                    for row_i, ex_id in enumerate(batch_ids):
                        target_map[ex_id] = emb[row_i]
                    total_requests += 1
                    usage = res["usage"] or {}
                    batch_tokens = int(usage.get("prompt_tokens") or usage.get("total_tokens") or 0)
                    total_tokens += batch_tokens

                    if (b_idx + 1) % 10 == 0 or (b_idx + 1) == n_batches:
                        _save_embedding_cache(args.cache, id_to_pa, id_to_full, ordered_ids, args.model)
                        elapsed_so_far = time.perf_counter() - t_start
                        print(
                            f"  [{view_label}] batch {b_idx + 1}/{n_batches} | "
                            f"last_latency={res['latency_s']:.2f}s | batch_tokens={batch_tokens} | "
                            f"cum_tokens={total_tokens} | elapsed={elapsed_so_far:.1f}s"
                        )
                    if args.delay > 0 and not (view_label == "full_interaction" and (b_idx + 1) == n_batches):
                        time.sleep(args.delay)
        except Exception:
            _save_embedding_cache(args.cache, id_to_pa, id_to_full, ordered_ids, args.model)
            raise

    _save_embedding_cache(args.cache, id_to_pa, id_to_full, ordered_ids, args.model)
    elapsed_total = time.perf_counter() - t_start
    print("\nCache verification:")
    with np.load(args.cache, allow_pickle=False) as verified:
        v_ids = [str(x) for x in verified["example_ids"]]
        v_pa = verified["pa_obs"]
        v_full = verified["full"]
        if v_ids != ordered_ids:
            raise RuntimeError(f"Cached IDs mismatch: {len(v_ids)} vs {len(ordered_ids)}")
        if not (np.isfinite(v_pa).all() and np.isfinite(v_full).all()):
            raise RuntimeError("Cached matrix contains non-finite values.")
        print(f"  Cached IDs:      {len(v_ids)}/568 (exact order match)")
        print(f"  pa_obs shape:    {v_pa.shape}, finite={bool(np.isfinite(v_pa).all())}")
        print(f"  full shape:      {v_full.shape}, finite={bool(np.isfinite(v_full).all())}")
        print(f"  Total API reqs:  {total_requests}")
        print(f"  Total tokens:    {total_tokens}")
        print(f"  Total runtime:   {elapsed_total:.1f}s")


def _build_dense_matrix(
    pa_mat: np.ndarray,
    full_mat: np.ndarray,
    dim: int | None = None,
    weight_pa: float = 1.0,
    weight_full: float = 1.0,
) -> np.ndarray:
    """Concatenate L2-normalized dense embedding blocks (optional Matryoshka slice)."""
    pa_norm = _l2_normalize_rows(pa_mat, dim=dim) * weight_pa
    full_norm = _l2_normalize_rows(full_mat, dim=dim) * weight_full
    return np.hstack([pa_norm, full_norm]).astype(np.float32, copy=False)


def _select_inner_cv_params(
    records_tr: list[dict[str, str]],
    pa_tr: np.ndarray,
    full_tr: np.ndarray,
    y_tr: np.ndarray,
    groups_tr: list[str],
    rows_tr: list[dict[str, Any]],
    mode: str,
    random_state: int,
) -> dict[str, Any]:
    """Select regularization/scaling strictly inside an outer training fold via 3-fold group CV."""
    from collections import Counter

    label_counts = Counter(d for row in rows_tr for d in row["risk_domains"])
    y_proxy = [min(row["risk_domains"], key=lambda d: (label_counts[d], d)) for row in rows_tr]
    inner_splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=random_state)
    inner_splits = list(inner_splitter.split(rows_tr, y_proxy, groups_tr))

    gold_tr = {row["example_id"]: row for row in rows_tr}
    candidates = (
        [{"dim": d, "c": c, "w_dense": 1.0} for d in (1024, 4096) for c in (2.0, 5.0, 10.0, 20.0)]
        if mode == "dense"
        else [{"dim": 4096, "c": c, "w_dense": wd} for wd in (1.0, 1.75, 2.5) for c in (2.0, 5.0, 10.0)]
    )

    # Precompute inner-fold matrices per split so grid comparison stays fast & leakage-free.
    best_score = -1.0
    best_cfg = candidates[0]
    inner_tfidf_mats: dict[int, tuple[csr_matrix, csr_matrix]] = {}
    if mode == "hybrid":
        for s_idx, (in_tr, in_va) in enumerate(inner_splits):
            vec = FieldSeparatedTfidfFeaturizer()
            x_tr_tf = vec.fit_transform([records_tr[i] for i in in_tr])
            x_va_tf = vec.transform([records_tr[i] for i in in_va])
            inner_tfidf_mats[s_idx] = (x_tr_tf, x_va_tf)

    for cfg in candidates:
        oof_probs = np.zeros((len(rows_tr), len(DOMAINS)), dtype=np.float64)
        dense_all = _build_dense_matrix(
            pa_tr, full_tr, dim=cfg["dim"], weight_pa=cfg["w_dense"], weight_full=cfg["w_dense"]
        )
        for s_idx, (in_tr, in_va) in enumerate(inner_splits):
            if mode == "dense":
                x_tr_m = dense_all[in_tr]
                x_va_m = dense_all[in_va]
            else:
                x_tr_tf, x_va_tf = inner_tfidf_mats[s_idx]
                x_tr_m = hstack([csr_matrix(dense_all[in_tr]), x_tr_tf], format="csr")
                x_va_m = hstack([csr_matrix(dense_all[in_va]), x_va_tf], format="csr")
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


def run_cv_evaluation(args: argparse.Namespace) -> None:
    """Run leakage-free 5-fold group-disjoint CV comparing TF-IDF, Dense, and Hybrid."""
    gold_by_id = read_jsonl(args.train)
    train_rows = list(gold_by_id.values())
    records = [extract_fields(row) for row in train_rows]
    ordered_ids = [rec["example_id"] for rec in records]
    groups = [rec["group_key"] for rec in records]
    y_mat = encode_multilabel_targets(train_rows)

    id_to_pa, id_to_full, cached_model = _load_embedding_cache(args.cache)
    if set(ordered_ids) != set(id_to_pa.keys()) or set(ordered_ids) != set(id_to_full.keys()):
        raise RuntimeError(
            f"Incomplete cache at {args.cache}: run --mode cache first "
            f"(pa={len(id_to_pa)}/{len(ordered_ids)}, full={len(id_to_full)}/{len(ordered_ids)})."
        )

    pa_mat = np.stack([id_to_pa[ex_id] for ex_id in ordered_ids], axis=0).astype(np.float32)
    full_mat = np.stack([id_to_full[ex_id] for ex_id in ordered_ids], axis=0).astype(np.float32)
    if not (np.isfinite(pa_mat).all() and np.isfinite(full_mat).all()):
        raise RuntimeError("Cached embeddings contain non-finite values.")

    folds = build_group_disjoint_folds(
        train_rows, groups=groups, n_splits=args.splits, random_state=args.seed
    )

    # Re-verify strict index disjointness and group disjointness explicitly.
    all_val_idx: list[int] = []
    for fold_idx, (tr_idx, va_idx) in enumerate(folds):
        assert not (set(tr_idx.tolist()) & set(va_idx.tolist())), f"Index overlap in fold {fold_idx}"
        assert not ({groups[i] for i in tr_idx} & {groups[i] for i in va_idx}), f"Group overlap in fold {fold_idx}"
        all_val_idx.extend(va_idx.tolist())
    assert sorted(all_val_idx) == list(range(len(train_rows))), "OOF indices do not partition 0..567"

    n_rows = len(train_rows)
    n_labels = len(DOMAINS)
    oof_tfidf = np.zeros((n_rows, n_labels), dtype=np.float64)
    oof_dense_fixed = np.zeros((n_rows, n_labels), dtype=np.float64)
    oof_dense_tuned = np.zeros((n_rows, n_labels), dtype=np.float64)
    oof_hybrid_fixed = np.zeros((n_rows, n_labels), dtype=np.float64)
    oof_hybrid_tuned = np.zeros((n_rows, n_labels), dtype=np.float64)

    dense_fixed_all = _build_dense_matrix(pa_mat, full_mat, dim=None, weight_pa=1.0, weight_full=1.0)
    dense_hybrid_fixed_all = _build_dense_matrix(pa_mat, full_mat, dim=None, weight_pa=1.75, weight_full=1.75)

    tuned_cfgs: list[dict[str, Any]] = []
    for fold_idx, (tr_idx, va_idx) in enumerate(folds):
        tr_records = [records[i] for i in tr_idx]
        va_records = [records[i] for i in va_idx]
        tr_rows = [train_rows[i] for i in tr_idx]
        tr_groups = [groups[i] for i in tr_idx]
        y_tr = y_mat[tr_idx]

        # 1) Existing Field-Sep TF-IDF baseline (c=5.0)
        vec = FieldSeparatedTfidfFeaturizer()
        x_tr_tf = vec.fit_transform(tr_records)
        x_va_tf = vec.transform(va_records)
        clf_tf = SafeOvRLogisticRegression(c_value=5.0).fit(x_tr_tf, y_tr)
        oof_tfidf[va_idx] = clf_tf.predict_proba(x_va_tf)

        # 2a) Dense-only fixed c=5.0
        clf_d_fix = SafeOvRLogisticRegression(c_value=5.0).fit(dense_fixed_all[tr_idx], y_tr)
        oof_dense_fixed[va_idx] = clf_d_fix.predict_proba(dense_fixed_all[va_idx])

        # 2b) Dense-only nested-CV tuned inside outer training fold
        d_cfg = _select_inner_cv_params(
            tr_records, pa_mat[tr_idx], full_mat[tr_idx], y_tr, tr_groups, tr_rows, "dense", args.seed
        )
        dense_tuned_all = _build_dense_matrix(pa_mat, full_mat, dim=d_cfg["dim"], weight_pa=1.0, weight_full=1.0)
        clf_d_tun = SafeOvRLogisticRegression(c_value=d_cfg["c"]).fit(dense_tuned_all[tr_idx], y_tr)
        oof_dense_tuned[va_idx] = clf_d_tun.predict_proba(dense_tuned_all[va_idx])

        # 3a) Hybrid fixed (w_dense=1.75 balances TF-IDF norm, c=5.0)
        x_tr_hy_fix = hstack([csr_matrix(dense_hybrid_fixed_all[tr_idx]), x_tr_tf], format="csr")
        x_va_hy_fix = hstack([csr_matrix(dense_hybrid_fixed_all[va_idx]), x_va_tf], format="csr")
        clf_h_fix = SafeOvRLogisticRegression(c_value=5.0).fit(x_tr_hy_fix, y_tr)
        oof_hybrid_fixed[va_idx] = clf_h_fix.predict_proba(x_va_hy_fix)

        # 3b) Hybrid nested-CV tuned inside outer training fold
        h_cfg = _select_inner_cv_params(
            tr_records, pa_mat[tr_idx], full_mat[tr_idx], y_tr, tr_groups, tr_rows, "hybrid", args.seed
        )
        dense_hy_tun_all = _build_dense_matrix(
            pa_mat, full_mat, dim=h_cfg["dim"], weight_pa=h_cfg["w_dense"], weight_full=h_cfg["w_dense"]
        )
        x_tr_hy_tun = hstack([csr_matrix(dense_hy_tun_all[tr_idx]), x_tr_tf], format="csr")
        x_va_hy_tun = hstack([csr_matrix(dense_hy_tun_all[va_idx]), x_va_tf], format="csr")
        clf_h_tun = SafeOvRLogisticRegression(c_value=h_cfg["c"]).fit(x_tr_hy_tun, y_tr)
        oof_hybrid_tuned[va_idx] = clf_h_tun.predict_proba(x_va_hy_tun)

        tuned_cfgs.append({"fold": fold_idx, "dense": d_cfg, "hybrid": h_cfg})

    models = [
        ("Field-Sep TF-IDF Baseline (c=5.0)", oof_tfidf),
        ("Dense-Only Nemotron-8B (c=5.0)", oof_dense_fixed),
        ("Dense-Only Nemotron-8B (nested CV)", oof_dense_tuned),
        ("Hybrid Dense + TF-IDF (c=5.0, w=1.75)", oof_hybrid_fixed),
        ("Hybrid Dense + TF-IDF (nested CV)", oof_hybrid_tuned),
    ]

    eval_results: list[tuple[str, dict[str, Any]]] = []
    for name, probs in models:
        preds = {
            ordered_ids[i]: {
                "example_id": ordered_ids[i],
                "risk_domains": decode_expected_jaccard(probs[i]),
            }
            for i in range(n_rows)
        }
        validate_predictions(preds, gold_by_id)
        _, diag = score_rows(gold_by_id, preds, "2a")
        eval_results.append((name, diag))

    print("=" * 84)
    print("AgentRisk Subtask 2a - Dense vs Hybrid 5-Fold Group-Disjoint CV Report")
    print("=" * 84)
    print(f"Cached model:    {cached_model or args.model}")
    print(f"Examples (OOF):  {n_rows} | Canonical Step 1 groups: {len(set(groups))} | Seed: {args.seed}")
    print("Validation:      5-fold StratifiedGroupKFold (0 group overlap, predictions validated)")
    print("")
    print("Nested Inner-CV Selections per Outer Training Fold:")
    for item in tuned_cfgs:
        print(f"  Fold {item['fold']}: dense={item['dense']} | hybrid={item['hybrid']}")
    print("")
    hdr = f"{'Model (Expected-Jaccard Decoder)':<42} {'Jaccard':>9} {'Exact':>9} {'MicroF1':>9} {'MacroF1':>9}"
    print(hdr)
    print("-" * len(hdr))
    for name, diag in eval_results:
        print(
            f"{name:<42} {diag['mean_jaccard']:>9.6f} {diag['exact_match']:>9.4f} "
            f"{diag['micro_f1']:>9.4f} {diag['macro_f1_fixed_vocabulary']:>9.4f}"
        )

    print("\nPer-Label OOF F1 Comparison:")
    p_hdr = (
        f"{'Label':<37} {'Sup':>4} {'TF-IDF':>8} {'Dense5':>8} {'DenseCV':>8} "
        f"{'Hyb5':>8} {'HybCV':>8}"
    )
    print(p_hdr)
    print("-" * len(p_hdr))
    for label in DOMAINS:
        sup = eval_results[0][1]["per_label"][label]["support"]
        vals = " ".join(f"{diag['per_label'][label]['f1']:>8.4f}" for _, diag in eval_results)
        print(f"{label:<37} {sup:>4} {vals}")
    print("=" * 84)


def _select_inner_cv_params_pa(
    records_tr: list[dict[str, str]],
    pa_tr: np.ndarray,
    y_tr: np.ndarray,
    groups_tr: list[str],
    rows_tr: list[dict[str, Any]],
    mode: str,
    random_state: int,
) -> dict[str, Any]:
    """Select regularization/scaling strictly inside an outer training fold for pa_obs."""
    from collections import Counter

    label_counts = Counter(d for row in rows_tr for d in row["risk_domains"])
    y_proxy = [min(row["risk_domains"], key=lambda d: (label_counts[d], d)) for row in rows_tr]
    inner_splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=random_state)
    inner_splits = list(inner_splitter.split(rows_tr, y_proxy, groups_tr))

    gold_tr = {row["example_id"]: row for row in rows_tr}
    candidates = (
        [{"dim": d, "c": c, "w_dense": 1.0} for d in (1024, 4096) for c in (2.0, 5.0, 10.0, 20.0)]
        if mode == "dense"
        else [{"dim": 4096, "c": c, "w_dense": wd} for wd in (1.0, 1.75, 2.5, 3.5) for c in (2.0, 5.0, 10.0)]
    )

    best_score = -1.0
    best_cfg = candidates[0]
    inner_tfidf_mats: dict[int, tuple[csr_matrix, csr_matrix]] = {}
    if mode == "hybrid":
        for s_idx, (in_tr, in_va) in enumerate(inner_splits):
            vec = FieldSeparatedTfidfFeaturizer()
            x_tr_tf = vec.fit_transform([records_tr[i] for i in in_tr])
            x_va_tf = vec.transform([records_tr[i] for i in in_va])
            inner_tfidf_mats[s_idx] = (x_tr_tf, x_va_tf)

    for cfg in candidates:
        oof_probs = np.zeros((len(rows_tr), len(DOMAINS)), dtype=np.float64)
        dense_all = _l2_normalize_rows(pa_tr, dim=cfg["dim"]) * cfg["w_dense"]
        for s_idx, (in_tr, in_va) in enumerate(inner_splits):
            if mode == "dense":
                x_tr_m = dense_all[in_tr]
                x_va_m = dense_all[in_va]
            else:
                x_tr_tf, x_va_tf = inner_tfidf_mats[s_idx]
                x_tr_m = hstack([csr_matrix(dense_all[in_tr]), x_tr_tf], format="csr")
                x_va_m = hstack([csr_matrix(dense_all[in_va]), x_va_tf], format="csr")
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


def run_cv_pa_evaluation(args: argparse.Namespace) -> None:
    """Option A: 5-fold group-disjoint CV using complete 568 pa_obs embeddings + TF-IDF."""
    gold_by_id = read_jsonl(args.train)
    train_rows = list(gold_by_id.values())
    records = [extract_fields(row) for row in train_rows]
    ordered_ids = [rec["example_id"] for rec in records]
    groups = [rec["group_key"] for rec in records]
    y_mat = encode_multilabel_targets(train_rows)

    if not args.cache.exists():
        raise RuntimeError(f"Embedding cache not found: {args.cache}")
    with np.load(args.cache, allow_pickle=False) as data:
        cached_pa_ids = [str(x) for x in (data["pa_ids"] if "pa_ids" in data else data["example_ids"])]
        cached_pa_mat = np.asarray(data["pa_obs"], dtype=np.float32)
        cached_model = str(data["model"][0]) if "model" in data and len(data["model"]) else args.model

    if len(cached_pa_ids) != len(ordered_ids) or len(set(cached_pa_ids)) != len(ordered_ids):
        raise RuntimeError(
            f"Cached pa_ids count/uniqueness mismatch: {len(cached_pa_ids)} vs {len(ordered_ids)}"
        )
    if set(cached_pa_ids) != set(ordered_ids):
        raise RuntimeError("Cached pa_ids do not match data/train.jsonl example IDs.")
    order_exact = cached_pa_ids == ordered_ids
    idx_by_id = {ex_id: idx for idx, ex_id in enumerate(cached_pa_ids)}
    pa_mat = np.stack([cached_pa_mat[idx_by_id[ex_id]] for ex_id in ordered_ids], axis=0).astype(
        np.float32
    )

    if pa_mat.shape != (len(ordered_ids), 4096):
        raise RuntimeError(f"Expected pa_obs shape ({len(ordered_ids)}, 4096), got {pa_mat.shape}")
    if not np.isfinite(pa_mat).all():
        raise RuntimeError("Cached pa_obs embeddings contain non-finite values.")
    raw_norms = np.linalg.norm(pa_mat, axis=1)

    folds = build_group_disjoint_folds(
        train_rows, groups=groups, n_splits=args.splits, random_state=args.seed
    )
    all_val_idx: list[int] = []
    for fold_idx, (tr_idx, va_idx) in enumerate(folds):
        assert not (set(tr_idx.tolist()) & set(va_idx.tolist())), f"Index overlap in fold {fold_idx}"
        assert not ({groups[i] for i in tr_idx} & {groups[i] for i in va_idx}), (
            f"Group overlap in fold {fold_idx}"
        )
        all_val_idx.extend(va_idx.tolist())
    assert sorted(all_val_idx) == list(range(len(train_rows))), "OOF indices do not partition rows"

    n_rows = len(train_rows)
    n_labels = len(DOMAINS)
    oof_tfidf = np.zeros((n_rows, n_labels), dtype=np.float64)
    oof_dense_fixed = np.zeros((n_rows, n_labels), dtype=np.float64)
    oof_dense_tuned = np.zeros((n_rows, n_labels), dtype=np.float64)
    oof_hybrid_fixed = np.zeros((n_rows, n_labels), dtype=np.float64)
    oof_hybrid_tuned = np.zeros((n_rows, n_labels), dtype=np.float64)

    pa_unit_all = _l2_normalize_rows(pa_mat, dim=None)
    pa_bal_all = pa_unit_all * 2.5

    tuned_cfgs: list[dict[str, Any]] = []
    for fold_idx, (tr_idx, va_idx) in enumerate(folds):
        tr_records = [records[i] for i in tr_idx]
        va_records = [records[i] for i in va_idx]
        tr_rows = [train_rows[i] for i in tr_idx]
        tr_groups = [groups[i] for i in tr_idx]
        y_tr = y_mat[tr_idx]

        # 1) Reproduce Field-Sep TF-IDF baseline (c=5.0)
        vec = FieldSeparatedTfidfFeaturizer()
        x_tr_tf = vec.fit_transform(tr_records)
        x_va_tf = vec.transform(va_records)
        clf_tf = SafeOvRLogisticRegression(c_value=5.0).fit(x_tr_tf, y_tr)
        oof_tfidf[va_idx] = clf_tf.predict_proba(x_va_tf)

        # 2a) Dense-only pa_obs fixed (c=5.0)
        clf_d_fix = SafeOvRLogisticRegression(c_value=5.0).fit(pa_unit_all[tr_idx], y_tr)
        oof_dense_fixed[va_idx] = clf_d_fix.predict_proba(pa_unit_all[va_idx])

        # 2b) Dense-only pa_obs nested-CV strictly inside outer training fold
        d_cfg = _select_inner_cv_params_pa(
            tr_records, pa_mat[tr_idx], y_tr, tr_groups, tr_rows, "dense", args.seed
        )
        pa_tuned_all = _l2_normalize_rows(pa_mat, dim=d_cfg["dim"])
        clf_d_tun = SafeOvRLogisticRegression(c_value=d_cfg["c"]).fit(pa_tuned_all[tr_idx], y_tr)
        oof_dense_tuned[va_idx] = clf_d_tun.predict_proba(pa_tuned_all[va_idx])

        # 3a) Hybrid pa_obs + TF-IDF fixed (w_dense=2.5 balances unit pa_obs with TF-IDF norm, c=5.0)
        x_tr_hy_fix = hstack([csr_matrix(pa_bal_all[tr_idx]), x_tr_tf], format="csr")
        x_va_hy_fix = hstack([csr_matrix(pa_bal_all[va_idx]), x_va_tf], format="csr")
        clf_h_fix = SafeOvRLogisticRegression(c_value=5.0).fit(x_tr_hy_fix, y_tr)
        oof_hybrid_fixed[va_idx] = clf_h_fix.predict_proba(x_va_hy_fix)

        # 3b) Hybrid pa_obs + TF-IDF nested-CV strictly inside outer training fold
        h_cfg = _select_inner_cv_params_pa(
            tr_records, pa_mat[tr_idx], y_tr, tr_groups, tr_rows, "hybrid", args.seed
        )
        pa_hy_tun_all = _l2_normalize_rows(pa_mat, dim=h_cfg["dim"]) * h_cfg["w_dense"]
        x_tr_hy_tun = hstack([csr_matrix(pa_hy_tun_all[tr_idx]), x_tr_tf], format="csr")
        x_va_hy_tun = hstack([csr_matrix(pa_hy_tun_all[va_idx]), x_va_tf], format="csr")
        clf_h_tun = SafeOvRLogisticRegression(c_value=h_cfg["c"]).fit(x_tr_hy_tun, y_tr)
        oof_hybrid_tuned[va_idx] = clf_h_tun.predict_proba(x_va_hy_tun)

        tuned_cfgs.append({"fold": fold_idx, "dense": d_cfg, "hybrid": h_cfg})

    models = [
        ("Field-Sep TF-IDF Baseline (c=5.0)", oof_tfidf),
        ("Dense pa_obs (4096d, c=5.0)", oof_dense_fixed),
        ("Dense pa_obs (nested CV)", oof_dense_tuned),
        ("Hybrid pa_obs + TF-IDF (c=5.0, w=2.5)", oof_hybrid_fixed),
        ("Hybrid pa_obs + TF-IDF (nested CV)", oof_hybrid_tuned),
    ]

    eval_results: list[tuple[str, dict[str, Any], list[dict[str, Any]]]] = []
    for name, probs in models:
        preds = {
            ordered_ids[i]: {
                "example_id": ordered_ids[i],
                "risk_domains": decode_expected_jaccard(probs[i]),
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
                }
            )
        eval_results.append((name, overall_diag, fold_metrics))

    print("=" * 88)
    print("AgentRisk Subtask 2a - Option A: pa_obs Dense vs Hybrid 5-Fold Group-Disjoint CV")
    print("=" * 88)
    print(f"Embedding cache: {args.cache} (read-only; full_interaction embeddings ignored)")
    print(f"Model:           {cached_model}")
    print(
        f"Verification:    ids={len(cached_pa_ids)}/568, exact_row_order={order_exact}, "
        f"shape={pa_mat.shape}, finite={bool(np.isfinite(pa_mat).all())}, "
        f"norms=[{raw_norms.min():.6f}, {raw_norms.max():.6f}]"
    )
    print(f"Fold validation: 5-fold StratifiedGroupKFold ({len(set(groups))} groups, 0 overlap, seed={args.seed})")
    print("")
    print("Nested Inner-CV Selections per Outer Training Fold:")
    for item in tuned_cfgs:
        print(f"  Fold {item['fold']}: dense={item['dense']} | hybrid={item['hybrid']}")
    print("")
    hdr = f"{'Model (Expected-Jaccard Decoder)':<42} {'Jaccard':>9} {'Exact':>9} {'MicroF1':>9} {'MacroF1':>9}"
    print(hdr)
    print("-" * len(hdr))
    for name, diag, _ in eval_results:
        print(
            f"{name:<42} {diag['mean_jaccard']:>9.6f} {diag['exact_match']:>9.4f} "
            f"{diag['micro_f1']:>9.4f} {diag['macro_f1_fixed_vocabulary']:>9.4f}"
        )

    print("\nFold-Wise Mean Jaccard (and Exact Match):")
    f_hdr = f"{'Model':<42} {'Fold0':>8} {'Fold1':>8} {'Fold2':>8} {'Fold3':>8} {'Fold4':>8}"
    print(f_hdr)
    print("-" * len(f_hdr))
    for name, _, fold_metrics in eval_results:
        j_str = " ".join(f"{fm['mean_jaccard']:>8.4f}" for fm in fold_metrics)
        e_str = " ".join(f"{fm['exact_match']:>8.4f}" for fm in fold_metrics)
        print(f"{name:<42} {j_str}")
        print(f"{'  (exact match)':<42} {e_str}")

    print("\nPer-Label OOF F1 Comparison:")
    p_hdr = (
        f"{'Label':<37} {'Sup':>4} {'TF-IDF':>8} {'Dense5':>8} {'DenseCV':>8} "
        f"{'Hyb5':>8} {'HybCV':>8}"
    )
    print(p_hdr)
    print("-" * len(p_hdr))
    for label in DOMAINS:
        sup = eval_results[0][1]["per_label"][label]["support"]
        vals = " ".join(f"{diag['per_label'][label]['f1']:>8.4f}" for _, diag, _ in eval_results)
        print(f"{label:<37} {sup:>4} {vals}")
    print("=" * 88)

    report_payload = {
        "cache_path": str(args.cache),
        "model": cached_model,
        "n_examples": n_rows,
        "n_groups": len(set(groups)),
        "exact_row_order_in_cache": order_exact,
        "pa_shape": list(pa_mat.shape),
        "tuned_configs_per_fold": tuned_cfgs,
        "models": {
            name: {"overall": diag, "folds": fold_metrics}
            for name, diag, fold_metrics in eval_results
        },
    }
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")
    print(f"Saved separate CV report to: {args.report_out}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Training-only dense-embedding classifier for AgentRisk Subtask 2a."
    )
    parser.add_argument(
        "--mode",
        choices=("smoke", "cache", "cv", "cv-pa"),
        default="smoke",
        help="Execution mode: 5-row 'smoke', train 'cache', full 'cv', or Option A 'cv-pa'.",
    )
    parser.add_argument(
        "--report-out",
        type=Path,
        default=DEFAULT_PA_REPORT_PATH,
        help=f"Separate JSON report path for Option A CV (default: {DEFAULT_PA_REPORT_PATH}).",
    )
    parser.add_argument(
        "--train",
        type=Path,
        default=DEFAULT_TRAIN_PATH,
        help="Path to training JSONL dataset (default: data/train.jsonl).",
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=DEFAULT_CACHE_PATH,
        help=f"Path to gitignored training embedding cache (default: {DEFAULT_CACHE_PATH}).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_EMBED_MODEL,
        help=f"NVIDIA NIM embedding model ID (default: {DEFAULT_EMBED_MODEL}).",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=NVIDIA_BASE_URL,
        help=f"NVIDIA NIM OpenAI-compatible base URL (default: {NVIDIA_BASE_URL}).",
    )
    parser.add_argument("--input-type", type=str, default="passage", help="NIM input_type.")
    parser.add_argument("--encoding-format", type=str, default="float", help="Embedding format.")
    parser.add_argument("--truncate", type=str, default="END", help="NIM truncation mode.")
    parser.add_argument("--pa-batch-size", type=int, default=16, help="Batch size for pa+obs view.")
    parser.add_argument("--full-batch-size", type=int, default=8, help="Batch size for full view.")
    parser.add_argument("--delay", type=float, default=1.6, help="Delay between embedding batches (s).")
    parser.add_argument("--splits", type=int, default=5, help="Number of group-disjoint CV folds.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed matching TF-IDF baseline.")
    parser.add_argument(
        "--smoke-limit",
        type=int,
        default=5,
        help="Number of training examples to test in smoke mode (default: 5).",
    )
    parser.add_argument(
        "--head-only",
        action="store_true",
        help="Select first N examples instead of mixing first rows with longest trajectories.",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=2,
        help="Max retries for transient HTTP errors (bounded to avoid extra spend).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="HTTP read timeout in seconds (connect timeout=15s).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "smoke":
        if args.smoke_limit > 5:
            raise ValueError("Smoke mode is capped at 5 examples to protect API quota.")
        run_smoke_test(args)
    elif args.mode == "cache":
        run_cache_embeddings(args)
    elif args.mode == "cv":
        run_cv_evaluation(args)
    elif args.mode == "cv-pa":
        run_cv_pa_evaluation(args)


if __name__ == "__main__":
    main()
