"""Feature construction for the second-stage ranker.

Every feature here is cheap to compute at serving time from precomputed artifacts.
Nothing needs a database round trip, which is what keeps p95 under the target.

Feature groups:
  retrieval   -- score and rank from each first-stage model, plus how many models
                 agreed on this candidate (agreement turns out to be a strong signal)
  item        -- popularity, average rating, price
  affinity    -- how much of this user's history shares the candidate's brand,
                 category, sub-category and price band
  context     -- how much history the user has, which lets the model learn to lean
                 on content for sparse users and on collaborative for dense ones
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_NAMES = [
    "ease_score", "ease_rank",
    "als_score", "als_rank",
    "content_score", "content_rank",
    "pop_score", "pop_rank",
    "n_sources",
    "item_pop_log", "item_avg_rating", "item_price_log",
    "brand_affinity", "category_affinity", "subcat_affinity",
    "price_band_gap",
    "user_history_len", "user_brand_entropy",
]

SOURCES = ["ease", "als", "content", "pop"]
_MISSING_RANK = 9999.0


def price_band(price: np.ndarray) -> np.ndarray:
    return np.digitize(price, bins=[350.0, 900.0, 2000.0]).astype(np.float32)


class ItemFeatureStore:
    """Static, item-level features. Built once, reused for every request."""

    def __init__(self, items: pd.DataFrame, train):
        pop = np.asarray(train.sum(axis=0)).ravel().astype(np.float32)
        self.pop_log = np.log1p(pop)
        self.avg_rating = items["avg_rating"].fillna(0.0).to_numpy(dtype=np.float32)
        price = items["price"].fillna(0.0).to_numpy(dtype=np.float32)
        self.price_log = np.log1p(price)
        self.price_band = price_band(price)

        self.brand_codes = items["brand"].astype("category").cat.codes.to_numpy()
        self.category_codes = items["category"].astype("category").cat.codes.to_numpy()
        self.subcat_codes = items["sub_category"].astype("category").cat.codes.to_numpy()


def user_affinity_profile(history: np.ndarray, store: ItemFeatureStore) -> dict:
    """Summarise a user's history into the counts the affinity features need."""
    if history.size == 0:
        return {
            "brand": {}, "category": {}, "subcat": {},
            "median_band": 1.0, "n": 0, "brand_entropy": 0.0,
        }

    def counts(codes: np.ndarray) -> dict:
        vals, cnt = np.unique(codes[history], return_counts=True)
        return dict(zip(vals.tolist(), (cnt / history.size).tolist()))

    brand = counts(store.brand_codes)
    probs = np.array(list(brand.values()), dtype=np.float64)
    entropy = float(-(probs * np.log2(probs + 1e-12)).sum()) if probs.size else 0.0

    return {
        "brand": brand,
        "category": counts(store.category_codes),
        "subcat": counts(store.subcat_codes),
        "median_band": float(np.median(store.price_band[history])),
        "n": int(history.size),
        "brand_entropy": entropy,
    }


def build_features(
    candidates: np.ndarray,
    source_scores: dict[str, np.ndarray],
    source_ranks: dict[str, dict[int, int]],
    profile: dict,
    store: ItemFeatureStore,
) -> np.ndarray:
    """Return an (n_candidates, len(FEATURE_NAMES)) float32 matrix."""
    n = len(candidates)
    out = np.zeros((n, len(FEATURE_NAMES)), dtype=np.float32)
    if n == 0:
        return out

    col = 0
    n_sources = np.zeros(n, dtype=np.float32)
    for src in SOURCES:
        scores = source_scores.get(src)
        out[:, col] = scores[candidates] if scores is not None else 0.0
        col += 1

        ranks = source_ranks.get(src, {})
        rank_col = np.array([ranks.get(int(c), _MISSING_RANK) for c in candidates], dtype=np.float32)
        out[:, col] = rank_col
        col += 1
        n_sources += (rank_col < _MISSING_RANK).astype(np.float32)

    out[:, col] = n_sources; col += 1
    out[:, col] = store.pop_log[candidates]; col += 1
    out[:, col] = store.avg_rating[candidates]; col += 1
    out[:, col] = store.price_log[candidates]; col += 1

    brand = profile["brand"]; category = profile["category"]; subcat = profile["subcat"]
    out[:, col] = [brand.get(int(store.brand_codes[c]), 0.0) for c in candidates]; col += 1
    out[:, col] = [category.get(int(store.category_codes[c]), 0.0) for c in candidates]; col += 1
    out[:, col] = [subcat.get(int(store.subcat_codes[c]), 0.0) for c in candidates]; col += 1
    out[:, col] = np.abs(store.price_band[candidates] - profile["median_band"]); col += 1

    out[:, col] = float(profile["n"]); col += 1
    out[:, col] = float(profile["brand_entropy"]); col += 1

    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
