"""Time-decayed popularity.

The baseline everyone skips and everyone should ship. It is genuinely hard to beat
on recall, it costs nothing to serve, and it is the correct answer for a brand-new
visitor. It is also the model to point at when explaining popularity bias: its
coverage is near zero, which is exactly why accuracy metrics alone are misleading.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

from ..config import MODEL
from .base import BaseRecommender


class PopularityRecommender(BaseRecommender):
    name = "popularity"

    def __init__(self, half_life_days: float = MODEL.popularity_half_life_days):
        super().__init__()
        self.half_life_days = half_life_days
        self.scores_: np.ndarray | None = None

    def fit(self, train: sp.csr_matrix, train_df: pd.DataFrame | None = None, **kwargs):
        self.n_users, self.n_items = train.shape

        if train_df is not None and "timestamp" in train_df.columns and len(train_df):
            newest = float(train_df["timestamp"].max())
            age_days = (newest - train_df["timestamp"].to_numpy(dtype=float)) / 86400.0
            weight = np.power(0.5, age_days / max(self.half_life_days, 1e-6))
            scores = np.zeros(self.n_items, dtype=np.float64)
            np.add.at(scores, train_df["item_idx"].to_numpy(), weight)
        else:
            scores = np.asarray(train.sum(axis=0)).ravel().astype(np.float64)

        # Log damping keeps a handful of hero SKUs from dominating everything.
        self.scores_ = np.log1p(scores).astype(np.float32)
        self._fitted = True
        return self

    def score_user(self, user_idx: int, history: np.ndarray) -> np.ndarray:
        self._check_fitted()
        return self.scores_
