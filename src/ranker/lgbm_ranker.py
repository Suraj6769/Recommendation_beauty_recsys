"""Stage two: ranking.

LightGBM with a lambdarank objective, trained on groups of (one positive, N sampled
negatives) drawn from the same candidate pool the serving path produces. Training on
the pool rather than on random negatives matters: the ranker's job is to separate
good candidates from plausible ones, and random negatives are trivially separable.

Avoiding leakage. The base models used to build ranker training data are refit on a
*reduced* training matrix with each user's last training interaction removed. That
removed interaction becomes the ranker's positive label. If the base models had been
fit on the full matrix, they would already encode the label and the ranker would
learn to trust them far more than it should.
"""

from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np

from ..config import RANKER, RankerConfig
from ..pipeline import candidates as cg
from .features import FEATURE_NAMES, ItemFeatureStore, build_features, user_affinity_profile


class LGBMRanker:
    name = "lgbm_ranker"

    def __init__(self, cfg: RankerConfig = RANKER):
        self.cfg = cfg
        self.booster: lgb.Booster | None = None
        self.feature_names = list(FEATURE_NAMES)

    def build_training_data(
        self,
        reduced_models: dict,
        reduced_train,
        labels: dict[int, int],
        store: ItemFeatureStore,
        max_users: int | None = 2500,
        seed: int = 42,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (X, y, group_sizes) for lambdarank."""
        rng = np.random.default_rng(seed)
        user_list = sorted(labels.keys())
        if max_users is not None and len(user_list) > max_users:
            user_list = sorted(rng.choice(user_list, max_users, replace=False).tolist())

        X_parts, y_parts, groups = [], [], []

        for u in user_list:
            positive = labels[u]
            start, end = reduced_train.indptr[u], reduced_train.indptr[u + 1]
            history = reduced_train.indices[start:end]
            if history.size == 0:
                continue

            cands, scores, ranks = cg.generate(reduced_models, u, history, self.cfg)
            if cands.size == 0:
                continue

            # The positive must be in the group even if retrieval missed it —
            # otherwise the ranker never sees a hard example of a missed candidate.
            negatives = cands[cands != positive]
            n_neg = min(self.cfg.n_negatives_per_positive, len(negatives))
            if n_neg == 0:
                continue
            sampled = rng.choice(negatives, n_neg, replace=False)
            group_items = np.concatenate([[positive], sampled])

            profile = user_affinity_profile(history, store)
            X_parts.append(build_features(group_items, scores, ranks, profile, store))
            y_parts.append(np.concatenate([[1], np.zeros(n_neg, dtype=int)]))
            groups.append(len(group_items))

        if not X_parts:
            raise RuntimeError("no ranker training groups were built")

        return np.vstack(X_parts), np.concatenate(y_parts), np.array(groups, dtype=np.int32)

    def fit(self, X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> "LGBMRanker":
        dataset = lgb.Dataset(X, label=y, group=groups, feature_name=self.feature_names)
        self.booster = lgb.train(
            self.cfg.lgbm_params,
            dataset,
            num_boost_round=self.cfg.n_estimators,
        )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.booster is None:
            raise RuntimeError("ranker has not been fitted")
        if X.shape[0] == 0:
            return np.array([], dtype=np.float32)
        return self.booster.predict(X, num_iteration=self.booster.best_iteration).astype(np.float32)

    def contributions(self, X: np.ndarray) -> np.ndarray:
        """Per-feature SHAP-style contributions. Last column is the base value."""
        if self.booster is None:
            raise RuntimeError("ranker has not been fitted")
        return self.booster.predict(X, pred_contrib=True)

    def feature_importance(self) -> dict[str, float]:
        if self.booster is None:
            return {}
        gains = self.booster.feature_importance(importance_type="gain")
        total = float(gains.sum()) or 1.0
        return {n: round(float(g) / total, 4) for n, g in zip(self.feature_names, gains)}

    def save(self, path: Path) -> None:
        if self.booster is None:
            raise RuntimeError("nothing to save")
        self.booster.save_model(str(path))

    @classmethod
    def load(cls, path: Path, cfg: RankerConfig = RANKER) -> "LGBMRanker":
        obj = cls(cfg)
        obj.booster = lgb.Booster(model_file=str(path))
        return obj
