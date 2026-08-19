"""Implicit-feedback ALS (Hu, Koren & Volinsky 2008), implemented directly.

Written out rather than pulling in the `implicit` package: it is about sixty lines,
it removes a compiled dependency that complicates free-tier deployment, and being
able to show the alternating least-squares update is worth more in an interview than
importing it.

The confidence trick: an unobserved (user, item) pair is treated as a weak negative
rather than a missing value, with confidence c = 1 + alpha * r on observed pairs.
The Gramian precomputation (Y^T Y) is what makes this tractable — without it you
would iterate over every unobserved pair, which is the entire matrix.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from ..config import MODEL
from .base import BaseRecommender


class ALSRecommender(BaseRecommender):
    name = "als"

    def __init__(
        self,
        factors: int = MODEL.als_factors,
        regularization: float = MODEL.als_regularization,
        iterations: int = MODEL.als_iterations,
        alpha: float = MODEL.als_alpha,
        seed: int = 42,
    ):
        super().__init__()
        self.factors = factors
        self.regularization = regularization
        self.iterations = iterations
        self.alpha = alpha
        self.seed = seed
        self.user_factors_: np.ndarray | None = None
        self.item_factors_: np.ndarray | None = None

    def fit(self, train: sp.csr_matrix, **kwargs):
        self.n_users, self.n_items = train.shape
        rng = np.random.default_rng(self.seed)

        Cui = (train * self.alpha).tocsr().astype(np.float64)
        Ciu = Cui.T.tocsr()

        X = rng.normal(0, 0.01, (self.n_users, self.factors))
        Y = rng.normal(0, 0.01, (self.n_items, self.factors))

        for _ in range(self.iterations):
            X = self._solve(Cui, Y)
            Y = self._solve(Ciu, X)

        self.user_factors_ = X.astype(np.float32)
        self.item_factors_ = Y.astype(np.float32)
        self._item_norms_ = np.linalg.norm(self.item_factors_, axis=1) + 1e-8
        self._fitted = True
        return self

    def _solve(self, Cxy: sp.csr_matrix, Y: np.ndarray) -> np.ndarray:
        """One half-step of ALS: solve for X holding Y fixed."""
        n = Cxy.shape[0]
        f = self.factors
        YtY = Y.T @ Y
        reg = self.regularization * np.eye(f)
        out = np.zeros((n, f))

        for i in range(n):
            start, end = Cxy.indptr[i], Cxy.indptr[i + 1]
            idx = Cxy.indices[start:end]
            if idx.size == 0:
                continue
            conf = Cxy.data[start:end]          # this is alpha * r
            Yi = Y[idx]

            # A = YtY + Yi^T diag(conf) Yi + reg;  b = Yi^T (conf + 1)
            A = YtY + (Yi.T * conf) @ Yi + reg
            b = Yi.T @ (conf + 1.0)
            out[i] = np.linalg.solve(A, b)
        return out

    def score_user(self, user_idx: int, history: np.ndarray) -> np.ndarray:
        self._check_fitted()
        if user_idx >= self.n_users:
            return np.zeros(self.n_items, dtype=np.float32)
        return (self.item_factors_ @ self.user_factors_[user_idx]).astype(np.float32)

    def similar_items(self, item_idx: int, k: int = 10):
        self._check_fitted()
        v = self.item_factors_[item_idx]
        sims = (self.item_factors_ @ v) / (self._item_norms_ * (np.linalg.norm(v) + 1e-8))
        sims[item_idx] = -np.inf
        k = min(k, sims.size)
        top = np.argpartition(-sims, k - 1)[:k]
        top = top[np.argsort(-sims[top])]
        return top, sims[top]
