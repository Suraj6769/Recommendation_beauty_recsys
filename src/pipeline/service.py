"""The serving object. Loads artifacts once, answers requests with no training.

This is the class the API wraps and the evaluation harness benchmarks, so the code
path evaluators exercise in the browser is the same one that produced the numbers in
the README. Keeping those two paths identical is the whole reason this layer exists.
"""

from __future__ import annotations

import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import ARTIFACT_DIR, RANKER, RankerConfig
from ..data.prepare import Dataset, load_dataset
from ..models.base import BaseRecommender, topk_from_scores
from ..ranker.explain import Explainer
from ..ranker.features import ItemFeatureStore, build_features, user_affinity_profile
from ..ranker.lgbm_ranker import LGBMRanker
from . import candidates as cg
from .rerank import apply_business_rules, mmr_rerank

STRATEGIES = ("hybrid", "ease", "als", "content", "popularity", "item_knn")


class RecommendationService:
    def __init__(
        self,
        dataset: Dataset,
        models: dict[str, BaseRecommender],
        ranker: LGBMRanker | None = None,
        cfg: RankerConfig = RANKER,
    ):
        self.ds = dataset
        self.models = models
        self.ranker = ranker
        self.cfg = cfg
        self.store = ItemFeatureStore(dataset.items, dataset.train)
        self.explainer = Explainer(dataset.items)
        self.content_embeddings = getattr(models.get("content"), "embeddings_", None)
        if self.content_embeddings is None:
            self.content_embeddings = np.zeros((dataset.n_items, 2), dtype=np.float32)

    # ---------- lookup helpers -------------------------------------------------

    def item_payload(self, item_idx: int) -> dict:
        row = self.ds.items.iloc[int(item_idx)]
        return {
            "item_id": str(row["item_id"]),
            "title": str(row["title"]),
            "brand": str(row["brand"]),
            "category": str(row["category"]),
            "sub_category": str(row["sub_category"]),
            "price": float(row["price"]),
            "avg_rating": float(row["avg_rating"]),
            "image_url": str(row.get("image_url", "")),
        }

    def resolve_seeds(self, seed_item_ids: list[str]) -> np.ndarray:
        idx = [self.ds.item_index(s) for s in seed_item_ids]
        return np.array([i for i in idx if i is not None], dtype=int)

    def sample_users(self, n: int = 12, seed: int = 0) -> list[dict]:
        """A handful of real user ids with enough history to demo well."""
        counts = np.diff(self.ds.train.indptr)
        eligible = np.where(counts >= 8)[0]
        rng = np.random.default_rng(seed)
        picked = rng.choice(eligible, min(n, len(eligible)), replace=False)
        return [
            {"user_id": str(self.ds.user_ids[u]), "n_interactions": int(counts[u])}
            for u in sorted(picked.tolist())
        ]

    def history_payload(self, user_id: str, limit: int = 12) -> list[dict]:
        u = self.ds.user_index(user_id)
        if u is None:
            return []
        history = self.ds.user_history(u)[-limit:]
        return [self.item_payload(i) for i in history]

    # ---------- recommendation -------------------------------------------------

    def recommend(
        self,
        user_id: str | None = None,
        seed_item_ids: list[str] | None = None,
        k: int = 12,
        strategy: str = "hybrid",
        mmr_lambda: float | None = None,
        explain: bool = True,
    ) -> dict:
        t0 = time.perf_counter()
        mmr_lambda = self.cfg.default_mmr_lambda if mmr_lambda is None else float(mmr_lambda)

        u = self.ds.user_index(user_id) if user_id else None
        history = self.ds.user_history(u) if u is not None else np.array([], dtype=int)
        seeds = self.resolve_seeds(seed_item_ids or [])
        basis = history if history.size else seeds
        cold_start = history.size == 0

        if basis.size == 0 and strategy != "popularity":
            # Nothing at all to personalise on — fall back honestly rather than
            # returning an empty page.
            strategy = "popularity"

        if strategy == "hybrid" and self.ranker is not None:
            items, scores, meta = self._hybrid(u, history, seeds, k, mmr_lambda, explain=explain)
        else:
            items, scores, meta = self._single_model(strategy, u, basis, k, mmr_lambda)

        results = []
        for rank, (item, score) in enumerate(zip(items, scores), start=1):
            payload = self.item_payload(item)
            payload["rank"] = rank
            payload["score"] = round(float(score), 5)
            payload["reason"] = meta.get("reasons", {}).get(int(item), {"primary_reason": "Picked for you"})
            results.append(payload)

        return {
            "user_id": user_id,
            "strategy": strategy,
            "cold_start": cold_start,
            "used_seed_items": [str(self.ds.item_ids[s]) for s in seeds] if cold_start else [],
            "mmr_lambda": round(mmr_lambda, 3),
            "n_candidates": int(meta.get("n_candidates", len(items))),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "recommendations": results,
        }

    def _single_model(self, strategy: str, u, basis: np.ndarray, k: int, mmr_lambda: float):
        key = {"popularity": "pop"}.get(strategy, strategy)
        model = self.models.get(key)
        if model is None:
            raise KeyError(f"strategy '{strategy}' is not available")

        user_idx = u if u is not None else -1
        scores = model.score_user(user_idx, basis)
        pool_size = max(k * 6, 60)
        pool, pool_scores = topk_from_scores(scores, pool_size, exclude=basis)

        ordered = mmr_rerank(pool, pool_scores, self.content_embeddings, k * 3, mmr_lambda)
        final = apply_business_rules(ordered, self.store.brand_codes, k, self.cfg.max_per_brand)
        final_scores = np.array([scores[i] for i in final], dtype=np.float32)

        reasons = {
            int(i): {"primary_reason": f"Ranked by the {strategy} model alone", "supporting_reasons": [],
                     "anchor_item": None, "evidence": []}
            for i in final
        }
        return final, final_scores, {"n_candidates": len(pool), "reasons": reasons}

    def _hybrid(self, u, history: np.ndarray, seeds: np.ndarray, k: int, mmr_lambda: float, explain: bool = True):
        user_idx = u if u is not None else -1
        cands, src_scores, src_ranks = cg.generate(
            self.models, user_idx, history, self.cfg, seed_items=seeds
        )
        if cands.size == 0:
            return self._single_model("popularity", u, history, k, mmr_lambda)

        basis = history if history.size else seeds
        profile = user_affinity_profile(basis, self.store)
        X = build_features(cands, src_scores, src_ranks, profile, self.store)
        scores = self.ranker.predict(X)

        # Re-rank a generous shortlist so MMR has room to work.
        shortlist_n = min(len(cands), max(k * 5, 60))
        order = np.argsort(-scores)[:shortlist_n]
        shortlist, shortlist_scores = cands[order], scores[order]

        ordered = mmr_rerank(shortlist, shortlist_scores, self.content_embeddings, k * 2, mmr_lambda)
        final = apply_business_rules(ordered, self.store.brand_codes, k, self.cfg.max_per_brand)

        score_lookup = dict(zip(cands.tolist(), scores.tolist()))
        final_scores = np.array([score_lookup.get(int(i), 0.0) for i in final], dtype=np.float32)

        reasons = {}
        if explain and len(final):
            positions = {int(c): p for p, c in enumerate(cands)}
            rows = np.array([positions[int(i)] for i in final if int(i) in positions], dtype=int)
            contribs = self.ranker.contributions(X[rows])
            for item, row in zip(final, contribs):
                reasons[int(item)] = self.explainer.explain(int(item), row, basis, self.models, profile)

        return final, final_scores, {"n_candidates": len(cands), "reasons": reasons}

    # ---------- product page ---------------------------------------------------

    def similar_items(self, item_id: str, k: int = 8, source: str = "ease") -> dict:
        idx = self.ds.item_index(item_id)
        if idx is None:
            return {"item_id": item_id, "found": False, "similar": []}

        model = self.models.get(source) or self.models.get("content")
        try:
            neighbours, sims = model.similar_items(idx, k=k * 2)
        except NotImplementedError:
            neighbours, sims = self.models["content"].similar_items(idx, k=k * 2)

        final = apply_business_rules(neighbours, self.store.brand_codes, k, self.cfg.max_per_brand)
        lookup = dict(zip(neighbours.tolist(), sims.tolist()))

        out = []
        for rank, item in enumerate(final, start=1):
            payload = self.item_payload(item)
            payload["rank"] = rank
            payload["score"] = round(float(lookup.get(int(item), 0.0)), 5)
            payload["reason"] = {"primary_reason": f"Frequently bought alongside this item ({source})"}
            out.append(payload)

        return {"item_id": item_id, "found": True, "anchor": self.item_payload(idx), "similar": out}

    def search(self, query: str, limit: int = 20) -> list[dict]:
        q = query.strip().lower()
        if not q:
            return []
        titles = self.ds.items["title"].str.lower()
        mask = titles.str.contains(q, regex=False)
        if not mask.any():
            mask = self.ds.items["brand"].str.lower().str.contains(q, regex=False)
        return [self.item_payload(i) for i in self.ds.items.index[mask][:limit]]

    # ---------- persistence ----------------------------------------------------

    @classmethod
    def load(cls, artifact_dir: Path = ARTIFACT_DIR) -> "RecommendationService":
        artifact_dir = Path(artifact_dir)
        ds = load_dataset()
        with open(artifact_dir / "models.pkl", "rb") as fh:
            models = pickle.load(fh)
        ranker_path = artifact_dir / "ranker.txt"
        ranker = LGBMRanker.load(ranker_path) if ranker_path.exists() else None
        return cls(ds, models, ranker)
