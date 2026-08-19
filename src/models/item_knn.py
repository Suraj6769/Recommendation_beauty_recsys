"""Item-item collaborative filtering on cosine similarity.

The classic Amazon "customers who bought this also bought" model. Kept because it
is a fair mid-tier baseline and because it gives the product page its similar-items
rail — its neighbourhoods are more interpretable than a factorisation's.

Note the shrinkage term: without it, two items co-purchased exactly once by one
user score a perfect similarity of 1.0, and the tail floods the neighbourhoods.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from ..config import MODEL
from .base import BaseRecommender


class ItemKNNRecommender(BaseRecommender):
    name = "item_knn"

    def __init__(self, k_neighbours: int = MODEL.knn_neighbours, shrinkage: float = 10.0):
        super().__init__()
        self.k_neighbours = k_neighbours
        self.shrinkage = shrinkage
        self.sim_: sp.csr_matrix | None = None

    def fit(self, train: sp.csr_matrix, **kwargs):
        self.n_users, self.n_items = train.shape
        X = train.tocsc().astype(np.float32)

        counts = np.asarray(X.sum(axis=0)).ravel()
        norms = np.sqrt(counts) + 1e-8

        # Co-occurrence: items x items.
        co = (X.T @ X).tocoo()

        denom = norms[co.row] * norms[co.col]
        shrink = co.data / (co.data + self.shrinkage)
        data = (co.data / denom) * shrink

        sim = sp.csr_matrix((data, (co.row, co.col)), shape=(self.n_items, self.n_items))
        sim.setdiag(0.0)
        sim.eliminate_zeros()

        self.sim_ = self._prune_to_topk(sim, self.k_neighbours)
        self._fitted = True
        return self

    @staticmethod
    def _prune_to_topk(sim: sp.csr_matrix, k: int) -> sp.csr_matrix:
        """Keep only the k strongest neighbours per row — smaller, faster, less noisy."""
        sim = sim.tocsr()
        rows, cols, vals = [], [], []
        for i in range(sim.shape[0]):
            start, end = sim.indptr[i], sim.indptr[i + 1]
            if start == end:
                continue
            idx = sim.indices[start:end]
            data = sim.data[start:end]
            if len(data) > k:
                keep = np.argpartition(-data, k - 1)[:k]
                idx, data = idx[keep], data[keep]
            rows.append(np.full(len(idx), i, dtype=np.int32))
            cols.append(idx)
            vals.append(data)
        if not rows:
            return sim
        return sp.csr_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=sim.shape,
        )

    def score_user(self, user_idx: int, history: np.ndarray) -> np.ndarray:
        self._check_fitted()
        if history.size == 0:
            return np.zeros(self.n_items, dtype=np.float32)
        return np.asarray(self.sim_[history].sum(axis=0)).ravel().astype(np.float32)

    def similar_items(self, item_idx: int, k: int = 10):
        self._check_fitted()
        row = self.sim_.getrow(item_idx)
        if row.nnz == 0:
            return np.array([], dtype=int), np.array([], dtype=np.float32)
        order = np.argsort(-row.data)[:k]
        return row.indices[order], row.data[order]
