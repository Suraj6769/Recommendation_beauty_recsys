"""Central configuration. Every tunable lives here so experiments stay reproducible."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("RECSYS_DATA_DIR", ROOT / "data"))
ARTIFACT_DIR = Path(os.getenv("RECSYS_ARTIFACT_DIR", ROOT / "artifacts"))
FRONTEND_DIR = ROOT / "frontend"

RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

for _d in (DATA_DIR, ARTIFACT_DIR, RAW_DIR, PROCESSED_DIR):
    _d.mkdir(parents=True, exist_ok=True)


@dataclass
class DataConfig:
    """Controls how raw interactions become a train/test dataset."""

    min_user_interactions: int = 5
    min_item_interactions: int = 5
    # Ratings at or above this count as a positive implicit signal.
    positive_rating_threshold: float = 4.0
    # Leave-one-out: the chronologically last interaction per user is held out.
    holdout_strategy: str = "leave_one_out"
    max_kcore_passes: int = 10
    random_seed: int = 42


@dataclass
class ModelConfig:
    # EASE: the single regularisation term. Higher = smoother, less overfit.
    ease_lambda: float = 250.0
    # ItemKNN neighbourhood size.
    knn_neighbours: int = 100
    # ALS latent factors. 32 wins on the sample dataset (~1.8k items) — more factors
    # overfit at this scale. Raise toward 128-256 on the full Amazon catalogue.
    als_factors: int = 32
    als_regularization: float = 0.05
    als_iterations: int = 15
    als_alpha: float = 20.0
    # Content tower: TF-IDF vocabulary then SVD down to this many dims.
    content_max_features: int = 20_000
    content_dims: int = 128
    # Set to "sbert" to swap in sentence-transformers (see src/models/content.py).
    content_backend: str = "tfidf"
    sbert_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    # Popularity uses exponential time decay with this half-life in days.
    popularity_half_life_days: float = 90.0


@dataclass
class RankerConfig:
    candidates_per_source: int = 200
    candidate_pool_size: int = 500
    n_negatives_per_positive: int = 12
    lgbm_params: dict = field(
        default_factory=lambda: {
            "objective": "lambdarank",
            "metric": "ndcg",
            "ndcg_eval_at": [10],
            "learning_rate": 0.023316599820888347,
            "num_leaves": 79,
            "min_data_in_leaf": 155,
            "feature_fraction": 0.805804015995388,
            "bagging_fraction": 0.5390766983050703,
            "bagging_freq": 1,
            "lambdarank_truncation_level": 30,
            "verbosity": -1,
            "seed": 42,
        }
    )
    n_estimators: int = 1693
    # MMR trade-off: 1.0 = pure relevance, 0.0 = pure diversity.
    default_mmr_lambda: float = 0.75
    # Never show more than this many items from one brand in a single feed.
    max_per_brand: int = 2


@dataclass
class EvalConfig:
    k_values: tuple = (5, 10, 20)
    primary_k: int = 10
    # Cap on evaluated users, for fast iteration. None = all users.
    max_eval_users: int | None = 3000


DATA = DataConfig()
MODEL = ModelConfig()
RANKER = RankerConfig()
EVAL = EvalConfig()
