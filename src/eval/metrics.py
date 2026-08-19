"""Metrics.

Split into two families on purpose, because reporting only the first is the most
common way to ship a recommender that scores well and behaves badly:

  Accuracy      -- did we put the held-out item near the top?
                   recall@k, hit rate@k, NDCG@k, MAP@k, MRR
  Beyond-accuracy -- is the catalogue actually being used, and is any single feed
                   worth scrolling? coverage, novelty, intra-list diversity, gini

A pure popularity model scores respectably on the first family and close to zero on
coverage. That contrast is the argument for the hybrid, and it is worth stating in
the README with the numbers next to it.
"""

from __future__ import annotations

import numpy as np


def hit_rate_at_k(ranked: np.ndarray, target: int, k: int) -> float:
    return float(target in ranked[:k])


def recall_at_k(ranked: np.ndarray, target: int, k: int) -> float:
    """With a single held-out item, recall@k collapses to hit rate. Kept separate
    because the signature generalises to multi-item ground truth."""
    return hit_rate_at_k(ranked, target, k)


def reciprocal_rank(ranked: np.ndarray, target: int) -> float:
    pos = np.flatnonzero(ranked == target)
    return float(1.0 / (pos[0] + 1)) if pos.size else 0.0


def ndcg_at_k(ranked: np.ndarray, target: int, k: int) -> float:
    """Single relevant item, so IDCG = 1 and DCG = 1/log2(rank+1)."""
    pos = np.flatnonzero(ranked[:k] == target)
    return float(1.0 / np.log2(pos[0] + 2)) if pos.size else 0.0


def average_precision_at_k(ranked: np.ndarray, target: int, k: int) -> float:
    """One relevant item, so AP = precision at the hit position = 1/rank."""
    pos = np.flatnonzero(ranked[:k] == target)
    return float(1.0 / (pos[0] + 1)) if pos.size else 0.0


def catalogue_coverage(all_recommended: list[np.ndarray], n_items: int) -> float:
    """Share of the catalogue that appears in at least one feed. Low coverage means
    most of the inventory is invisible, which is a merchandising problem long before
    it is an ML problem."""
    if not all_recommended:
        return 0.0
    seen = set()
    for r in all_recommended:
        seen.update(int(x) for x in r)
    return len(seen) / n_items


def novelty(all_recommended: list[np.ndarray], item_popularity: np.ndarray) -> float:
    """Mean self-information, -log2(p(i)). High = the feed surfaces the tail."""
    if not all_recommended:
        return 0.0
    total = item_popularity.sum()
    if total <= 0:
        return 0.0
    p = np.clip(item_popularity / total, 1e-12, None)
    surprise = -np.log2(p)
    return float(np.mean([surprise[r].mean() for r in all_recommended if len(r)]))


def intra_list_diversity(ranked: np.ndarray, embeddings: np.ndarray) -> float:
    """1 - mean pairwise cosine similarity within one feed. Low means the feed is
    ten variations of the same product."""
    if len(ranked) < 2:
        return 0.0
    vecs = embeddings[ranked]
    norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-8
    vecs = vecs / norms
    sims = vecs @ vecs.T
    n = len(ranked)
    off_diagonal = (sims.sum() - np.trace(sims)) / (n * (n - 1))
    return float(1.0 - off_diagonal)


def gini_coefficient(all_recommended: list[np.ndarray], n_items: int) -> float:
    """0 = every item recommended equally, 1 = one item takes all the exposure."""
    exposure = np.zeros(n_items, dtype=np.float64)
    for r in all_recommended:
        for i in r:
            exposure[int(i)] += 1
    total = exposure.sum()
    if total == 0:
        return 0.0
    x = np.sort(exposure)
    n = len(x)
    index = np.arange(1, n + 1)
    return float((2 * (index * x).sum()) / (n * total) - (n + 1) / n)


def personalisation(all_recommended: list[np.ndarray]) -> float:
    """1 - mean Jaccard overlap between feeds. A popularity model scores ~0 here:
    everyone sees the same page."""
    if len(all_recommended) < 2:
        return 0.0
    sample = all_recommended[:400]
    sets = [set(int(x) for x in r) for r in sample]
    overlaps = []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            union = sets[i] | sets[j]
            if union:
                overlaps.append(len(sets[i] & sets[j]) / len(union))
    return float(1.0 - np.mean(overlaps)) if overlaps else 0.0
