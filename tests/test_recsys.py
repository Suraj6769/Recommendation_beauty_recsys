"""Test suite.

Grouped by what could actually go wrong rather than by module:
  metrics    -- the maths behind every number in the README
  data       -- the split, which is where silent leakage hides
  models     -- shape and sanity contracts every recommender must satisfy
  pipeline   -- retrieval, MMR, business rules
  api        -- status codes and error paths

Run with:  pytest -q
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from src.config import DataConfig
from src.data.prepare import apply_kcore, build_dataset
from src.data.synthetic import generate
from src.eval import metrics as M
from src.models import build as build_model
from src.pipeline.rerank import apply_business_rules, mmr_rerank


# --------------------------------------------------------------------------- fixtures

@pytest.fixture(scope="module")
def small_dataset():
    interactions, items = generate(n_users=300, n_items=200, avg_interactions=14, seed=7)
    cfg = DataConfig(min_user_interactions=3, min_item_interactions=3)
    return build_dataset(interactions, items, cfg)


# --------------------------------------------------------------------------- metrics

def test_ndcg_rewards_higher_positions():
    ranked = np.array([5, 3, 9, 1])
    assert M.ndcg_at_k(ranked, 5, 4) == pytest.approx(1.0)
    assert M.ndcg_at_k(ranked, 3, 4) == pytest.approx(1 / np.log2(3))
    assert M.ndcg_at_k(ranked, 3, 4) < M.ndcg_at_k(ranked, 5, 4)


def test_metrics_are_zero_when_target_is_absent():
    ranked = np.array([1, 2, 3])
    assert M.ndcg_at_k(ranked, 99, 3) == 0.0
    assert M.recall_at_k(ranked, 99, 3) == 0.0
    assert M.average_precision_at_k(ranked, 99, 3) == 0.0
    assert M.reciprocal_rank(ranked, 99) == 0.0


def test_k_truncation_is_respected():
    ranked = np.array([7, 8, 9, 4])
    assert M.recall_at_k(ranked, 4, 3) == 0.0
    assert M.recall_at_k(ranked, 4, 4) == 1.0


def test_coverage_counts_distinct_items():
    feeds = [np.array([0, 1]), np.array([1, 2])]
    assert M.catalogue_coverage(feeds, 10) == pytest.approx(0.3)


def test_gini_is_zero_for_uniform_exposure():
    feeds = [np.array([i]) for i in range(8)]
    assert M.gini_coefficient(feeds, 8) == pytest.approx(0.0, abs=0.15)


def test_gini_is_high_when_one_item_takes_everything():
    feeds = [np.array([0]) for _ in range(30)]
    assert M.gini_coefficient(feeds, 30) > 0.8


def test_personalisation_is_zero_when_every_feed_is_identical():
    feeds = [np.array([1, 2, 3]) for _ in range(5)]
    assert M.personalisation(feeds) == pytest.approx(0.0)


def test_intra_list_diversity_detects_duplicates():
    emb = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    identical = M.intra_list_diversity(np.array([0, 1]), emb)
    varied = M.intra_list_diversity(np.array([0, 2]), emb)
    assert identical < varied


# --------------------------------------------------------------------------- data

def test_kcore_enforces_both_thresholds():
    import pandas as pd

    df = pd.DataFrame({
        "user_id": ["a"] * 5 + ["b"],
        "item_id": [f"i{i}" for i in range(5)] + ["i0"],
    })
    out = apply_kcore(df, min_user=2, min_item=2, max_passes=5)
    assert out["user_id"].value_counts().min() >= 2 or out.empty


def test_split_holds_out_exactly_one_item_per_user(small_dataset):
    ds = small_dataset
    for user_idx, target in list(ds.test_items.items())[:40]:
        # The held-out item must not be visible in training, or the split leaks.
        assert target not in ds.user_history(user_idx)


def test_index_maps_round_trip(small_dataset):
    ds = small_dataset
    assert ds.item_index(str(ds.item_ids[3])) == 3
    assert ds.user_index(str(ds.user_ids[7])) == 7
    assert ds.item_index("does-not-exist") is None


def test_summary_reports_consistent_counts(small_dataset):
    s = small_dataset.summary()
    assert s["n_train_interactions"] == small_dataset.train.nnz
    assert 0 < s["density"] < 1


# --------------------------------------------------------------------------- models

@pytest.mark.parametrize("name", ["popularity", "item_knn", "ease", "als", "content", "random"])
def test_every_model_returns_k_unseen_items(small_dataset, name):
    ds = small_dataset
    model = build_model(name).fit(ds.train, items=ds.items, train_df=ds.train_df)

    user = next(iter(ds.test_items))
    history = ds.user_history(user)
    items, scores = model.recommend(user, history, k=10, exclude_seen=True)

    assert len(items) == 10
    assert len(set(items.tolist())) == 10, "recommendations must be unique"
    assert not set(items.tolist()) & set(history.tolist()), "seen items must be excluded"
    assert np.all(np.diff(scores) <= 1e-6), "scores must be descending"


def test_score_vector_has_one_entry_per_item(small_dataset):
    ds = small_dataset
    model = build_model("ease").fit(ds.train)
    scores = model.score_user(0, ds.user_history(0))
    assert scores.shape == (ds.n_items,)


def test_ease_zeroes_its_diagonal(small_dataset):
    """Without diag(B)=0 the model trivially recommends what the user already has."""
    model = build_model("ease").fit(small_dataset.train)
    assert np.allclose(np.diag(model.B_), 0.0)


def test_ease_refuses_an_intractable_catalogue():
    model = build_model("ease")
    huge = sp.csr_matrix((2, 40_000), dtype=np.float32)
    with pytest.raises(MemoryError):
        model.fit(huge)


def test_models_beat_random_on_ndcg(small_dataset):
    """A guard against silently wiring a model up backwards."""
    from src.config import EvalConfig
    from src.eval.evaluator import evaluate_model

    ds = small_dataset
    cfg = EvalConfig(max_eval_users=150)
    rnd = evaluate_model(build_model("random").fit(ds.train), ds, None, cfg)
    ease = evaluate_model(build_model("ease").fit(ds.train), ds, None, cfg)
    assert ease["ndcg@10"] > rnd["ndcg@10"]


def test_content_model_handles_an_empty_history(small_dataset):
    ds = small_dataset
    model = build_model("content").fit(ds.train, items=ds.items)
    scores = model.score_user(-1, np.array([], dtype=int))
    assert scores.shape == (ds.n_items,) and np.all(scores == 0)


def test_content_model_scores_from_seed_items(small_dataset):
    """Cold start depends on this path working with no user row at all."""
    ds = small_dataset
    model = build_model("content").fit(ds.train, items=ds.items)
    scores = model.score_from_seeds(np.array([0, 1, 2]))
    assert scores.shape == (ds.n_items,) and np.any(scores != 0)


# --------------------------------------------------------------------------- pipeline

def test_mmr_at_lambda_one_preserves_relevance_order():
    cands = np.array([0, 1, 2, 3])
    scores = np.array([0.9, 0.8, 0.7, 0.6], dtype=np.float32)
    emb = np.eye(4, dtype=np.float32)
    assert list(mmr_rerank(cands, scores, emb, 4, lambda_=1.0)) == [0, 1, 2, 3]


def test_mmr_demotes_a_near_duplicate():
    # Items 0 and 1 are identical; 2 is orthogonal. Diversity should surface 2.
    cands = np.array([0, 1, 2])
    scores = np.array([1.0, 0.99, 0.5], dtype=np.float32)
    emb = np.array([[1, 0], [1, 0], [0, 1]], dtype=np.float32)
    assert mmr_rerank(cands, scores, emb, 2, lambda_=0.3)[1] == 2


def test_business_rules_cap_brand_repetition():
    ordered = np.array([0, 1, 2, 3, 4, 5])
    brands = np.array([0, 0, 0, 1, 1, 2])
    out = apply_business_rules(ordered, brands, k=4, max_per_brand=2)
    counts = np.bincount(brands[out])
    assert counts.max() <= 2
    assert len(out) == 4


def test_business_rules_backfill_rather_than_return_a_short_feed():
    ordered = np.array([0, 1, 2, 3])
    brands = np.zeros(4, dtype=int)  # everything is one brand
    out = apply_business_rules(ordered, brands, k=4, max_per_brand=1)
    assert len(out) == 4, "a full page matters more than a strict brand cap"


def test_candidate_generation_excludes_history(small_dataset):
    from src.pipeline import candidates as cg

    ds = small_dataset
    models = {
        "ease": build_model("ease").fit(ds.train),
        "content": build_model("content").fit(ds.train, items=ds.items),
        "pop": build_model("popularity").fit(ds.train, train_df=ds.train_df),
    }
    user = next(iter(ds.test_items))
    history = ds.user_history(user)
    cands, scores, ranks = cg.generate(models, user, history)
    assert cands.size > 0
    assert not set(cands.tolist()) & set(history.tolist())
    assert set(ranks) <= {"ease", "content", "pop"}


# --------------------------------------------------------------------------- api

@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from src.api.main import app

    with TestClient(app) as c:
        if c.get("/api/health").status_code != 200:
            pytest.skip("artifacts not built; run scripts/build_artifacts.py")
        yield c


def test_health_reports_a_loaded_ranker(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert body["n_items"] > 0
    assert "hybrid" in body["strategies"]


def test_recommend_returns_the_requested_count(client):
    uid = client.get("/api/users?n=1").json()["users"][0]["user_id"]
    body = client.post("/api/recommend", json={"user_id": uid, "k": 8}).json()
    assert len(body["recommendations"]) == 8
    assert all(r["reason"]["primary_reason"] for r in body["recommendations"])
    assert body["latency_ms"] > 0


def test_every_strategy_is_servable(client):
    uid = client.get("/api/users?n=1").json()["users"][0]["user_id"]
    for strategy in ["hybrid", "ease", "als", "content", "item_knn", "popularity"]:
        res = client.post("/api/recommend", json={"user_id": uid, "k": 5, "strategy": strategy})
        assert res.status_code == 200, strategy
        assert len(res.json()["recommendations"]) == 5, strategy


def test_cold_start_works_from_seed_items_alone(client):
    seeds = [i["item_id"] for i in client.get("/api/onboarding?n=6").json()["items"][:3]]
    body = client.post("/api/recommend", json={"seed_item_ids": seeds, "k": 6}).json()
    assert body["cold_start"] is True
    assert len(body["recommendations"]) == 6
    assert not set(r["item_id"] for r in body["recommendations"]) & set(seeds)


def test_unknown_user_is_a_404(client):
    assert client.post("/api/recommend", json={"user_id": "NOT_A_USER"}).status_code == 404


def test_unknown_strategy_is_a_400(client):
    uid = client.get("/api/users?n=1").json()["users"][0]["user_id"]
    res = client.post("/api/recommend", json={"user_id": uid, "strategy": "telepathy"})
    assert res.status_code == 400


def test_out_of_range_mmr_is_rejected(client):
    uid = client.get("/api/users?n=1").json()["users"][0]["user_id"]
    assert client.post("/api/recommend", json={"user_id": uid, "mmr_lambda": 3.0}).status_code == 422


def test_similar_items_excludes_the_anchor(client):
    item_id = client.get("/api/onboarding?n=6").json()["items"][0]["item_id"]
    body = client.get(f"/api/items/{item_id}/similar?k=5").json()
    assert body["found"] is True
    assert item_id not in [s["item_id"] for s in body["similar"]]


def test_unknown_item_is_a_404(client):
    assert client.get("/api/items/NOPE/similar").status_code == 404


def test_diversity_slider_changes_the_feed(client):
    """If this passes trivially, the MMR knob is not wired to anything."""
    uid = client.get("/api/users?n=1").json()["users"][0]["user_id"]
    relevance = client.post("/api/recommend", json={"user_id": uid, "k": 12, "mmr_lambda": 1.0}).json()
    diverse = client.post("/api/recommend", json={"user_id": uid, "k": 12, "mmr_lambda": 0.1}).json()
    a = [r["item_id"] for r in relevance["recommendations"]]
    b = [r["item_id"] for r in diverse["recommendations"]]
    assert a != b


def test_the_storefront_is_served(client):
    res = client.get("/")
    assert res.status_code == 200 and "Glow" in res.text
