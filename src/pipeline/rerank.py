"""Stage three: diversity and business rules.

A ranker optimising NDCG will happily return ten near-identical foundations, because
if one is relevant they all are. That is a great offline score and a terrible page.

Maximal Marginal Relevance picks greedily, discounting each candidate by how similar
it already is to what has been selected:

    MMR(i) = lambda * relevance(i) - (1 - lambda) * max_sim(i, selected)

lambda is exposed in the UI so evaluators can watch the trade-off happen live, which
is more convincing than a paragraph claiming the knob exists.
"""

from __future__ import annotations

import numpy as np

from ..config import RANKER, RankerConfig


def _normalise(x: np.ndarray) -> np.ndarray:
    if x.size == 0:
        return x
    lo, hi = float(x.min()), float(x.max())
    return np.full_like(x, 0.5) if hi - lo < 1e-9 else (x - lo) / (hi - lo)


def mmr_rerank(
    candidates: np.ndarray,
    scores: np.ndarray,
    embeddings: np.ndarray,
    k: int,
    lambda_: float = RANKER.default_mmr_lambda,
) -> np.ndarray:
    """Greedy MMR selection. Returns reordered item indices."""
    if candidates.size == 0:
        return candidates
    k = min(k, len(candidates))
    if lambda_ >= 0.999:
        return candidates[np.argsort(-scores)][:k]

    rel = _normalise(scores)
    vecs = embeddings[candidates]
    vecs = vecs / (np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-8)
    sim = vecs @ vecs.T

    selected = [int(np.argmax(rel))]
    remaining = set(range(len(candidates))) - set(selected)

    while len(selected) < k and remaining:
        rest = np.fromiter(remaining, dtype=int)
        max_sim = sim[np.ix_(rest, selected)].max(axis=1)
        mmr = lambda_ * rel[rest] - (1.0 - lambda_) * max_sim
        pick = int(rest[int(np.argmax(mmr))])
        selected.append(pick)
        remaining.discard(pick)

    return candidates[np.array(selected, dtype=int)]


def apply_business_rules(
    ordered: np.ndarray,
    brand_codes: np.ndarray,
    k: int,
    max_per_brand: int = RANKER.max_per_brand,
) -> np.ndarray:
    """Cap brand repetition. A feed that is eight products from one brand looks like
    a paid placement whether or not it was one."""
    if ordered.size == 0:
        return ordered
    kept, spill, counts = [], [], {}
    for item in ordered:
        b = int(brand_codes[item])
        if counts.get(b, 0) < max_per_brand:
            kept.append(int(item))
            counts[b] = counts.get(b, 0) + 1
        else:
            spill.append(int(item))
        if len(kept) >= k:
            break
    # Backfill from the spill rather than returning a short feed.
    if len(kept) < k:
        kept.extend(spill[: k - len(kept)])
    return np.array(kept[:k], dtype=int)
