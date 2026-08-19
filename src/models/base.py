"""Common interface. Every model implements fit/score_user, and gets recommend for free."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import scipy.sparse as sp


class BaseRecommender(ABC):
    name: str = "base"

    def __init__(self) -> None:
        self.n_users: int = 0
        self.n_items: int = 0
        self._fitted: bool = False

    @abstractmethod
    def fit(self, train: sp.csr_matrix, **kwargs) -> "BaseRecommender":
        ...

    @abstractmethod
    def score_user(self, user_idx: int, history: np.ndarray) -> np.ndarray:
        """Return a dense score vector of length n_items for one user."""

    def recommend(
        self,
        user_idx: int,
        history: np.ndarray,
        k: int = 10,
        exclude_seen: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (item_indices, scores) for the top-k items."""
        scores = self.score_user(user_idx, history).astype(np.float32, copy=True)
        if exclude_seen and history.size:
            scores[history] = -np.inf

        k = min(k, scores.size)
        # argpartition is O(n) vs O(n log n) for a full sort — matters at 500k items.
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return top, scores[top]

    def similar_items(self, item_idx: int, k: int = 10) -> tuple[np.ndarray, np.ndarray]:
        """Item-to-item neighbours. Models without a native notion of this raise."""
        raise NotImplementedError(f"{self.name} does not expose item similarity")

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError(f"{self.name} has not been fitted")


def topk_from_scores(scores: np.ndarray, k: int, exclude: np.ndarray | None = None):
    scores = scores.astype(np.float32, copy=True)
    if exclude is not None and exclude.size:
        scores[exclude] = -np.inf
    k = min(k, scores.size)
    top = np.argpartition(-scores, k - 1)[:k]
    top = top[np.argsort(-scores[top])]
    return top, scores[top]
