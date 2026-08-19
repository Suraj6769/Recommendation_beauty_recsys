#!/usr/bin/env python3
"""One command that goes from raw data to a servable, evaluated system.

    python scripts/build_artifacts.py --source synthetic
    python scripts/build_artifacts.py --source amazon --max-rows 3000000

Steps:
  1. load raw interactions (synthetic generator or the real Amazon dump)
  2. k-core filter and chronological leave-one-out split
  3. fit every first-stage model on the training matrix
  4. refit the first-stage models on a *reduced* matrix and train the ranker on it
     (see src/ranker/lgbm_ranker.py for why the second fit exists)
  5. evaluate every model plus the hybrid through one shared harness
  6. write artifacts/ and docs/EVALUATION.md
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import ARTIFACT_DIR, DATA, EVAL, PROCESSED_DIR, ROOT  # noqa: E402
from src.data.prepare import build_dataset, load_dataset, save_dataset  # noqa: E402
from src.eval.evaluator import evaluate_model, to_markdown_table  # noqa: E402
from src.models import build as build_model  # noqa: E402
from src.pipeline.service import RecommendationService  # noqa: E402
from src.ranker.features import ItemFeatureStore  # noqa: E402
from src.ranker.lgbm_ranker import LGBMRanker  # noqa: E402

MODEL_KEYS = {"pop": "popularity", "item_knn": "item_knn", "ease": "ease", "als": "als", "content": "content"}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_raw(source: str, max_rows: int | None, n_users: int, n_items: int):
    if source == "amazon":
        from src.data.amazon import load as load_amazon

        log("loading Amazon Reviews 2023 (beauty)")
        return load_amazon(max_rows=max_rows)

    from src.data.synthetic import generate

    log(f"generating synthetic catalogue ({n_users} users, {n_items} items)")
    return generate(n_users=n_users, n_items=n_items, seed=DATA.random_seed)


def fit_models(train: sp.csr_matrix, items, train_df, skip: set[str] | None = None) -> dict:
    skip = skip or set()
    models = {}
    for key, name in MODEL_KEYS.items():
        if key in skip:
            continue
        t0 = time.perf_counter()
        try:
            model = build_model(name).fit(train, items=items, train_df=train_df)
        except MemoryError as exc:
            log(f"  {name}: skipped ({exc})")
            continue
        models[key] = model
        log(f"  {name}: fitted in {time.perf_counter() - t0:.1f}s")
    return models


def reduce_train(train: sp.csr_matrix) -> tuple[sp.csr_matrix, dict[int, int]]:
    """Drop each user's last training interaction; those become ranker labels."""
    train = train.tocsr()
    labels: dict[int, int] = {}
    rows, cols = [], []
    for u in range(train.shape[0]):
        start, end = train.indptr[u], train.indptr[u + 1]
        items = train.indices[start:end]
        if items.size >= 2:
            labels[u] = int(items[-1])
            items = items[:-1]
        rows.append(np.full(items.size, u, dtype=np.int32))
        cols.append(items)
    reduced = sp.csr_matrix(
        (np.ones(sum(len(c) for c in cols), dtype=np.float32),
         (np.concatenate(rows), np.concatenate(cols))),
        shape=train.shape,
    )
    reduced.sort_indices()
    return reduced, labels


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["synthetic", "amazon"], default="synthetic")
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--n-users", type=int, default=4000)
    ap.add_argument("--n-items", type=int, default=3000)
    ap.add_argument("--ranker-users", type=int, default=2500)
    ap.add_argument("--eval-users", type=int, default=EVAL.max_eval_users)
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--reuse-data", action="store_true", help="reuse data/processed if present")
    args = ap.parse_args()

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    (ROOT / "docs").mkdir(exist_ok=True)

    # --- 1-2. data ---------------------------------------------------------
    if args.reuse_data and (PROCESSED_DIR / "train.npz").exists():
        log("reusing data/processed")
        ds = load_dataset()
    else:
        interactions, items = load_raw(args.source, args.max_rows, args.n_users, args.n_items)
        log(f"raw: {len(interactions):,} interactions, {len(items):,} items")
        ds = build_dataset(interactions, items)
        save_dataset(ds)
    log(f"dataset: {json.dumps(ds.summary())}")

    # --- 3. first-stage models on the full training matrix -----------------
    log("fitting serving models")
    models = fit_models(ds.train, ds.items, ds.train_df)

    # --- 4. ranker -----------------------------------------------------------
    log("building leakage-safe ranker training split")
    reduced, labels = reduce_train(ds.train)
    reduced_models = fit_models(reduced, ds.items, ds.train_df, skip={"item_knn"})

    store = ItemFeatureStore(ds.items, ds.train)
    ranker = LGBMRanker()
    t0 = time.perf_counter()
    X, y, groups = ranker.build_training_data(
        reduced_models, reduced, labels, store, max_users=args.ranker_users
    )
    log(f"  ranker training set: {X.shape[0]:,} rows in {len(groups):,} groups "
        f"({time.perf_counter() - t0:.1f}s)")
    ranker.fit(X, y, groups)
    log(f"  top features: {sorted(ranker.feature_importance().items(), key=lambda kv: -kv[1])[:5]}")

    # --- 5. artifacts --------------------------------------------------------
    with open(ARTIFACT_DIR / "models.pkl", "wb") as fh:
        pickle.dump(models, fh, protocol=pickle.HIGHEST_PROTOCOL)
    ranker.save(ARTIFACT_DIR / "ranker.txt")
    (ARTIFACT_DIR / "feature_importance.json").write_text(
        json.dumps(ranker.feature_importance(), indent=2)
    )
    log(f"artifacts written to {ARTIFACT_DIR}")

    if args.skip_eval:
        return

    # --- 6. evaluation -------------------------------------------------------
    log("evaluating")
    EVAL.max_eval_users = args.eval_users
    content_emb = getattr(models.get("content"), "embeddings_", None)
    service = RecommendationService(ds, models, ranker)

    rows = []
    for key, label in [("random", "random"), ("pop", "popularity"), ("item_knn", "item_knn"),
                       ("content", "content"), ("als", "als"), ("ease", "ease")]:
        model = models.get(key) if key != "random" else build_model("random").fit(ds.train)
        if model is None:
            continue
        t0 = time.perf_counter()
        rows.append(evaluate_model(model, ds, content_emb, EVAL, label=label))
        log(f"  {label}: {time.perf_counter() - t0:.1f}s")

    log("  hybrid (retrieval + LightGBM + MMR)")
    rows.append(_evaluate_hybrid(service, ds, content_emb))

    table = to_markdown_table(rows)
    print("\n" + table + "\n")

    (ARTIFACT_DIR / "evaluation.json").write_text(json.dumps(rows, indent=2))
    _write_eval_doc(ROOT / "docs" / "EVALUATION.md", ds, rows, table, ranker)
    log("wrote docs/EVALUATION.md")


def _evaluate_hybrid(service: RecommendationService, ds, content_emb):
    """Wrap the service in the BaseRecommender contract so it goes through the
    identical harness as every other model. No special-casing, no separate split."""
    from src.models.base import BaseRecommender

    class HybridAdapter(BaseRecommender):
        name = "hybrid"

        def fit(self, train, **kwargs):
            return self

        def score_user(self, user_idx, history):
            raise NotImplementedError

        def recommend(self, user_idx, history, k=10, exclude_seen=True):
            user_id = str(ds.user_ids[user_idx])
            out = service.recommend(user_id=user_id, k=k, strategy="hybrid", explain=False)
            idx = [ds.item_index(r["item_id"]) for r in out["recommendations"]]
            idx = [i for i in idx if i is not None]
            return np.array(idx, dtype=int), np.arange(len(idx), 0, -1, dtype=np.float32)

    return evaluate_model(HybridAdapter(), ds, content_emb, EVAL, label="hybrid")


def _write_eval_doc(path: Path, ds, rows, table, ranker) -> None:
    importance = sorted(ranker.feature_importance().items(), key=lambda kv: -kv[1])[:10]
    imp_table = "\n".join(f"| {k} | {v:.4f} |" for k, v in importance)
    path.write_text(
        f"""# Evaluation

Generated by `scripts/build_artifacts.py`. Every number below comes from one shared
harness (`src/eval/evaluator.py`) run against the same chronological leave-one-out
split, so the models are directly comparable.

## Dataset

```json
{json.dumps(ds.summary(), indent=2)}
```

## Protocol

- **Split**: chronological leave-one-out. Each user's most recent interaction is held
  out; everything earlier is training. A random split would let a model see a user's
  future to predict their past.
- **Filtering**: {DATA.min_user_interactions}-core on users and items, ratings below
  {DATA.positive_rating_threshold} dropped as non-positive implicit signal.
- **Exclusion**: items already in a user's training history are removed from their
  ranking, so a model cannot score by re-recommending known purchases.
- **Metrics at k={EVAL.primary_k}** unless stated.

## Results

{table}

### Reading the table

- **Recall / NDCG / MAP / MRR** — accuracy. Did the held-out item land near the top?
- **Coverage** — share of the catalogue appearing in at least one feed. A popularity
  model scores near zero: most inventory is invisible to every shopper.
- **Novelty** — mean self-information of recommended items. Higher means the feed
  reaches past the bestseller list.
- **Personalisation** — 1 minus mean Jaccard overlap between users' feeds. A
  popularity model tends toward zero because everybody sees the same page.
- **ILD** — intra-list diversity within a single feed. Low means ten near-duplicates.
- **p95 ms** — end-to-end scoring latency per request.

Accuracy alone is not the objective. A model that wins on recall while scoring near
zero on coverage and personalisation is a bestseller list wearing a recommender's
clothes, and it will underperform online even though it looks fine offline.

## Ranker feature importance

| Feature | Normalised gain |
|---|---|
{imp_table}

## Caveats

- Offline metrics are a proxy for online behaviour. They measure whether the model
  reproduces what the user did next given what they already did — not whether a
  different recommendation would have performed better. Only an interleaving
  experiment or A/B test answers that.
- Single-item ground truth makes recall@k equal to hit rate@k. With multi-item
  ground truth the two diverge; the metric functions already generalise.
- Held-out items the user would have bought anyway (restocks, refills) inflate every
  model equally, so the *ranking* between models remains informative even where the
  absolute numbers are optimistic.
"""
    )


if __name__ == "__main__":
    main()
