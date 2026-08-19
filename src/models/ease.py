"""EASE — Embarrassingly Shallow Autoencoder (Steck, WWW 2019).

Learns a full item-item weight matrix B by minimising ||X - XB||^2 + lambda*||B||^2
subject to diag(B) = 0. That constraint is what stops the trivial solution B = I.

The whole model is one closed-form expression:

    P = (X^T X + lambda*I)^-1
    B = I - P * diag(1 / diag(P))
    diag(B) = 0

No gradient descent, no epochs, no learning rate, one hyperparameter. It routinely
matches or beats deep sequential models on standard benchmarks, which makes it a
genuinely good argument against reaching for a neural model by default.

Cost: it inverts an n_items x n_items dense matrix, so memory is O(n_items^2). At
~30k items that is ~7GB in float64 and it stops being practical. Past that point the
production move is to shard by category or fall back to ALS — noted in the limitations
section of the README rather than hidden.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from ..config import MODEL
from .base import BaseRecommender

MAX_SAFE_ITEMS = 30_000


class EASERecommender(BaseRecommender):
    name = "ease"

    def __init__(self, reg_lambda: float = MODEL.ease_lambda):
        super().__init__()
        self.reg_lambda = reg_lambda
        self.B_: np.ndarray | None = None

    def fit(self, train: sp.csr_matrix, **kwargs):
        self.n_users, self.n_items = train.shape

        if self.n_items > MAX_SAFE_ITEMS:
            raise MemoryError(
                f"EASE needs a dense {self.n_items}x{self.n_items} inverse "
                f"(~{self.n_items ** 2 * 8 / 1e9:.1f}GB). Shard by category or use ALS."
            )

        X = train.astype(np.float32)
        G = (X.T @ X).toarray().astype(np.float64)

        diag_indices = np.diag_indices(self.n_items)
        G[diag_indices] += self.reg_lambda

        P = np.linalg.inv(G)
        B = P / (-np.diag(P))
        B[diag_indices] = 0.0

        self.B_ = B.astype(np.float32)
        self._fitted = True
        return self

    def score_user(self, user_idx: int, history: np.ndarray) -> np.ndarray:
        self._check_fitted()
        if history.size == 0:
            return np.zeros(self.n_items, dtype=np.float32)
        # Sum the rows of B for everything the user interacted with.
        return self.B_[history].sum(axis=0)

    def similar_items(self, item_idx: int, k: int = 10):
        self._check_fitted()
        row = self.B_[item_idx].copy()
        row[item_idx] = -np.inf
        k = min(k, row.size)
        top = np.argpartition(-row, k - 1)[:k]
        top = top[np.argsort(-row[top])]
        return top, row[top]
