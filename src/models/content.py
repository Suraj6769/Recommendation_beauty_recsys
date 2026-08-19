"""Content tower — the only path that can reach an item with zero interactions.

Default backend is TF-IDF over title/brand/category/description, reduced with
truncated SVD to a dense 128-dim space (LSA). Deliberate choice over
sentence-transformers as the default:

  - it installs and runs anywhere, including a 512MB free-tier container
  - it trains in seconds instead of requiring a GPU or a 90MB model download
  - on short, keyword-dense product text it is competitive with dense embeddings

Set MODEL.content_backend = "sbert" to swap in all-MiniLM-L6-v2 when the deployment
target can afford it. The interface is identical, so nothing else changes.

Known weakness, documented rather than hidden: this representation is shade-blind.
"Foundation - 220 Natural Beige" and "Foundation - 500 Deep Espresso" share almost
every token, so they land next to each other in the space despite being unusable
substitutes for each other. See the failure-cases section of EVALUATION.md.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from ..config import MODEL
from .base import BaseRecommender


def build_item_text(items: pd.DataFrame) -> pd.Series:
    """Weight the structured fields by repeating them — brand and category matter
    more than any single word of marketing copy."""
    return (
        items["title"].fillna("")
        + " "
        + (items["brand"].fillna("") + " ") * 3
        + (items["category"].fillna("") + " ") * 2
        + (items["sub_category"].fillna("") + " ") * 3
        + items["description"].fillna("")
    ).str.lower()


class ContentRecommender(BaseRecommender):
    name = "content"

    def __init__(
        self,
        dims: int = MODEL.content_dims,
        max_features: int = MODEL.content_max_features,
        backend: str = MODEL.content_backend,
    ):
        super().__init__()
        self.dims = dims
        self.max_features = max_features
        self.backend = backend
        self.embeddings_: np.ndarray | None = None
        self.vectorizer_ = None
        self.svd_ = None

    def fit(self, train: sp.csr_matrix, items: pd.DataFrame | None = None, **kwargs):
        if items is None:
            raise ValueError("ContentRecommender.fit requires the items catalogue")
        self.n_users, self.n_items = train.shape
        text = build_item_text(items)

        if self.backend == "sbert":
            self.embeddings_ = self._fit_sbert(text)
        else:
            self.embeddings_ = self._fit_tfidf(text)

        self._fitted = True
        return self

    def _fit_tfidf(self, text: pd.Series) -> np.ndarray:
        self.vectorizer_ = TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=(1, 2),
            min_df=2,
            sublinear_tf=True,
            stop_words="english",
        )
        tfidf = self.vectorizer_.fit_transform(text)
        dims = min(self.dims, min(tfidf.shape) - 1)
        self.svd_ = TruncatedSVD(n_components=dims, random_state=42)
        emb = self.svd_.fit_transform(tfidf)
        return normalize(emb).astype(np.float32)

    def _fit_sbert(self, text: pd.Series) -> np.ndarray:
        from sentence_transformers import SentenceTransformer  # optional dependency

        model = SentenceTransformer(MODEL.sbert_model)
        emb = model.encode(
            text.tolist(),
            batch_size=128,
            show_progress_bar=True,
            normalize_embeddings=True,
        )
        return np.asarray(emb, dtype=np.float32)

    def user_profile(self, history: np.ndarray) -> np.ndarray:
        """A user is the (normalised) centroid of what they have interacted with."""
        if history.size == 0:
            return np.zeros(self.embeddings_.shape[1], dtype=np.float32)
        vec = self.embeddings_[history].mean(axis=0)
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    def score_user(self, user_idx: int, history: np.ndarray) -> np.ndarray:
        self._check_fitted()
        profile = self.user_profile(history)
        if not profile.any():
            return np.zeros(self.n_items, dtype=np.float32)
        return (self.embeddings_ @ profile).astype(np.float32)

    def score_from_seeds(self, seed_items: np.ndarray) -> np.ndarray:
        """Cold-start entry point: score against a handful of picked items."""
        return self.score_user(-1, np.asarray(seed_items, dtype=int))

    def similar_items(self, item_idx: int, k: int = 10):
        self._check_fitted()
        sims = self.embeddings_ @ self.embeddings_[item_idx]
        sims[item_idx] = -np.inf
        k = min(k, sims.size)
        top = np.argpartition(-sims, k - 1)[:k]
        top = top[np.argsort(-sims[top])]
        return top, sims[top]
