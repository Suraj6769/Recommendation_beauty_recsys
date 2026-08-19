"""Model registry. Adding a model means adding one line here and nothing else."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .als import ALSRecommender
from .base import BaseRecommender, topk_from_scores
from .content import ContentRecommender, build_item_text
from .ease import EASERecommender
from .item_knn import ItemKNNRecommender
from .popularity import PopularityRecommender


class RandomRecommender(BaseRecommender):
    """The floor. If a model cannot beat this, something is wired wrong."""

    name = "random"

    def __init__(self, seed: int = 42):
        super().__init__()
        self.rng = np.random.default_rng(seed)

    def fit(self, train: sp.csr_matrix, **kwargs):
        self.n_users, self.n_items = train.shape
        self._fitted = True
        return self

    def score_user(self, user_idx: int, history: np.ndarray) -> np.ndarray:
        self._check_fitted()
        return self.rng.random(self.n_items).astype(np.float32)


REGISTRY: dict[str, type[BaseRecommender]] = {
    "random": RandomRecommender,
    "popularity": PopularityRecommender,
    "item_knn": ItemKNNRecommender,
    "ease": EASERecommender,
    "als": ALSRecommender,
    "content": ContentRecommender,
}


def build(name: str, **kwargs) -> BaseRecommender:
    if name not in REGISTRY:
        raise KeyError(f"unknown model '{name}'. available: {sorted(REGISTRY)}")
    return REGISTRY[name](**kwargs)


__all__ = [
    "REGISTRY",
    "build",
    "BaseRecommender",
    "RandomRecommender",
    "PopularityRecommender",
    "ItemKNNRecommender",
    "EASERecommender",
    "ALSRecommender",
    "ContentRecommender",
    "build_item_text",
    "topk_from_scores",
]
