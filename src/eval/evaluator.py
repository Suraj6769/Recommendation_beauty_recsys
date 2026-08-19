"""Runs every model through one identical harness and emits the ablation table.

One harness for all models is the point. Different splits or different exclusion
rules per model is how people accidentally publish a win that does not exist.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from ..config import EVAL, EvalConfig
from ..data.prepare import Dataset
from . import metrics as M


def evaluate_model(
    model,
    ds: Dataset,
    content_embeddings: np.ndarray | None = None,
    cfg: EvalConfig = EVAL,
    label: str | None = None,
) -> dict:
    """Score one model against the held-out interaction for every eligible user."""
    k_max = max(cfg.k_values)
    user_indices = sorted(ds.test_items.keys())

    if cfg.max_eval_users is not None and len(user_indices) > cfg.max_eval_users:
        rng = np.random.default_rng(42)
        user_indices = sorted(rng.choice(user_indices, cfg.max_eval_users, replace=False).tolist())

    item_popularity = np.asarray(ds.train.sum(axis=0)).ravel()

    acc = {f"{m}@{k}": [] for k in cfg.k_values for m in ("recall", "ndcg", "map", "hit")}
    mrr_scores: list[float] = []
    ild_scores: list[float] = []
    feeds: list[np.ndarray] = []
    latencies: list[float] = []

    for u in user_indices:
        history = ds.user_history(u)
        target = ds.test_items[u]

        t0 = time.perf_counter()
        ranked, _ = model.recommend(u, history, k=k_max, exclude_seen=True)
        latencies.append((time.perf_counter() - t0) * 1000.0)

        feeds.append(ranked[: cfg.primary_k])
        mrr_scores.append(M.reciprocal_rank(ranked, target))

        if content_embeddings is not None:
            ild_scores.append(M.intra_list_diversity(ranked[: cfg.primary_k], content_embeddings))

        for k in cfg.k_values:
            acc[f"recall@{k}"].append(M.recall_at_k(ranked, target, k))
            acc[f"ndcg@{k}"].append(M.ndcg_at_k(ranked, target, k))
            acc[f"map@{k}"].append(M.average_precision_at_k(ranked, target, k))
            acc[f"hit@{k}"].append(M.hit_rate_at_k(ranked, target, k))

    row: dict = {"model": label or getattr(model, "name", "model"), "n_users": len(user_indices)}
    for key, values in acc.items():
        row[key] = round(float(np.mean(values)), 5) if values else 0.0

    row["mrr"] = round(float(np.mean(mrr_scores)), 5)
    row["coverage"] = round(M.catalogue_coverage(feeds, ds.n_items), 5)
    row["novelty"] = round(M.novelty(feeds, item_popularity), 4)
    row["gini"] = round(M.gini_coefficient(feeds, ds.n_items), 4)
    row["personalisation"] = round(M.personalisation(feeds), 4)
    row["ild"] = round(float(np.mean(ild_scores)), 4) if ild_scores else None
    row["latency_p50_ms"] = round(float(np.percentile(latencies, 50)), 2)
    row["latency_p95_ms"] = round(float(np.percentile(latencies, 95)), 2)
    return row


def to_markdown_table(rows: list[dict], primary_k: int = EVAL.primary_k) -> str:
    """The table that goes straight into the README."""
    cols = [
        ("model", "Model"),
        (f"recall@{primary_k}", f"Recall@{primary_k}"),
        (f"ndcg@{primary_k}", f"NDCG@{primary_k}"),
        (f"map@{primary_k}", f"MAP@{primary_k}"),
        ("mrr", "MRR"),
        ("coverage", "Coverage"),
        ("novelty", "Novelty"),
        ("personalisation", "Personalisation"),
        ("ild", "ILD"),
        ("latency_p95_ms", "p95 ms"),
    ]
    header = "| " + " | ".join(h for _, h in cols) + " |"
    sep = "|" + "|".join("---" for _ in cols) + "|"
    lines = [header, sep]
    for r in rows:
        cells = []
        for key, _ in cols:
            v = r.get(key)
            cells.append("n/a" if v is None else (f"{v:.4f}" if isinstance(v, float) else str(v)))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def results_frame(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows).set_index("model")
