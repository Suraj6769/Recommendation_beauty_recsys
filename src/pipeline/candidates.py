"""Stage one: retrieval.

The job here is recall, not precision. Pull a few hundred plausible items cheaply
from several different views of the catalogue, then let the expensive ranker sort
them out. Each source covers a different failure of the others:

  ease     -- strong collaborative signal, but blind to items with no interactions
  als      -- smoother, generalises better on sparse users, weaker on the head
  content  -- the only source that can retrieve a brand-new SKU
  pop      -- the safety net; guarantees a non-empty feed for anyone
"""

from __future__ import annotations

import numpy as np

from ..config import RANKER, RankerConfig
from ..models.base import topk_from_scores


def generate(
    models: dict,
    user_idx: int,
    history: np.ndarray,
    cfg: RankerConfig = RANKER,
    seed_items: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, dict[int, int]]]:
    """Return (candidate item indices, per-source score vectors, per-source rank maps).

    seed_items lets a brand-new user (no row in the training matrix) get a feed from
    a handful of onboarding picks — content and item-item both work from an arbitrary
    item set, so cold start is not a special case in the code, only in the inputs.
    """
    basis = history if history.size else (seed_items if seed_items is not None else np.array([], dtype=int))

    source_scores: dict[str, np.ndarray] = {}
    source_ranks: dict[str, dict[int, int]] = {}
    pools: list[np.ndarray] = []

    for src in ("ease", "als", "content", "pop"):
        model = models.get(src)
        if model is None:
            continue

        if src == "pop":
            scores = model.score_user(user_idx, basis)
        elif src == "als" and history.size == 0:
            # ALS has no factor vector for an unknown user; skip rather than fake one.
            continue
        else:
            scores = model.score_user(user_idx, basis)

        if scores is None or not np.isfinite(scores).any():
            continue

        source_scores[src] = scores.astype(np.float32)
        top, _ = topk_from_scores(scores, cfg.candidates_per_source, exclude=basis)
        source_ranks[src] = {int(item): rank for rank, item in enumerate(top)}
        pools.append(top)

    if not pools:
        return np.array([], dtype=int), source_scores, source_ranks

    candidates = np.unique(np.concatenate(pools))
    if basis.size:
        candidates = candidates[~np.isin(candidates, basis)]

    # Trim to the pool budget, keeping whatever the most sources agreed on.
    if len(candidates) > cfg.candidate_pool_size:
        agreement = np.array(
            [sum(1 for r in source_ranks.values() if int(c) in r) for c in candidates],
            dtype=np.float32,
        )
        best_rank = np.array(
            [min((r.get(int(c), 10_000) for r in source_ranks.values()), default=10_000) for c in candidates],
            dtype=np.float32,
        )
        order = np.lexsort((best_rank, -agreement))
        candidates = candidates[order[: cfg.candidate_pool_size]]

    return np.sort(candidates), source_scores, source_ranks
