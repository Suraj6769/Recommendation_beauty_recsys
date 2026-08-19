#!/usr/bin/env python3
"""Hyperparameter tuning for the LightGBM ranker using Optuna.

Usage:
  python scripts/tune_ranker.py --n-trials 50

This script builds a leakage-safe ranker training set (same as
`scripts/build_artifacts.py`), splits users into train/validation, and
optimises LightGBM hyperparameters to maximise mean NDCG@10 on the validation set.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import optuna
import scipy.sparse as sp
import lightgbm as lgb

# Allow `python scripts/tune_ranker.py` to resolve the repo's `src` package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import ARTIFACT_DIR, DATA
from src.data.synthetic import generate
from src.data.prepare import build_dataset, load_dataset, save_dataset
from src.models import build as build_model
from src.ranker.lgbm_ranker import LGBMRanker
from src.ranker.features import ItemFeatureStore
from src.pipeline import candidates as cg
from src.eval import metrics as M


def reduce_train(train: sp.csr_matrix) -> tuple[sp.csr_matrix, dict[int, int]]:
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


def build_models(train, items, train_df, skip=None):
    skip = skip or set()
    models = {}
    keys = {"pop": "popularity", "item_knn": "item_knn", "ease": "ease", "als": "als", "content": "content"}
    for key, name in keys.items():
        if key in skip:
            continue
        try:
            model = build_model(name).fit(train, items=items, train_df=train_df)
        except MemoryError:
            print(f"  {name}: skipped (MemoryError)")
            continue
        models[key] = model
    return models


def mean_ndcg_for_groups(preds: np.ndarray, groups: np.ndarray, y: np.ndarray, k: int = 10) -> float:
    out = []
    idx = 0
    for g in groups:
        g = int(g)
        if g <= 0:
            continue
        block = preds[idx: idx + g]
        labels = y[idx: idx + g]
        # the positive is encoded as label==1
        pos_idx = np.flatnonzero(labels == 1)
        if pos_idx.size == 0:
            idx += g
            continue
        target_pos = pos_idx[0]
        order = np.argsort(block)[::-1]
        ranked = order
        # map target_pos within group to absolute item id for ndcg helper
        # here we pass the position index as the 'target' and simulate ranking indices
        # ndcg_at_k expects an array of item ids; we'll create a mapping where
        # the 'target' is target_pos and compare by equality on positions.
        # To reuse ndcg_at_k, build an array of indices where 'target' equals target_pos.
        # Construct ranked indices as positions 0..g-1 ordered by score.
        ranked_positions = ranked
        out.append(M.ndcg_at_k(ranked_positions, target_pos, k))
        idx += g
    return float(np.mean(out)) if out else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-trials", type=int, default=30)
    ap.add_argument("--n-users", type=int, default=4000)
    ap.add_argument("--n-items", type=int, default=3000)
    ap.add_argument("--max-users", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    start = time.time()

    # Load or build dataset
    if (Path.cwd() / "data" / "processed" / "train.npz").exists():
        print("Reusing processed dataset")
        ds = load_dataset()
    else:
        print(f"Generating synthetic dataset ({args.n_users} users, {args.n_items} items)")
        interactions, items = generate(n_users=args.n_users, n_items=args.n_items, seed=args.seed)
        ds = build_dataset(interactions, items)
        save_dataset(ds)

    print(json.dumps(ds.summary()))

    # Fit full models and then build reduced training split
    print("Fitting full models")
    full_models = build_models(ds.train, ds.items, ds.train_df)

    reduced, labels = reduce_train(ds.train)
    print("Fitting reduced models")
    reduced_models = build_models(reduced, ds.items, ds.train_df, skip={"item_knn"})

    store = ItemFeatureStore(ds.items, ds.train)
    ranker = LGBMRanker()
    X, y, groups = ranker.build_training_data(reduced_models, reduced, labels, store, max_users=args.max_users, seed=args.seed)

    # split users (groups) into train/val by users (first 80% -> train)
    n_users = len(groups)
    split = max(1, int(n_users * 0.8))
    train_end = int(np.sum(groups[:split]))

    X_train, y_train, groups_train = X[:train_end], y[:train_end], groups[:split]
    X_val, y_val, groups_val = X[train_end:], y[train_end:], groups[split:]

    print(f"Training groups: {len(groups_train)}, Validation groups: {len(groups_val)}")

    def objective(trial: optuna.Trial) -> float:
        params = {
            "objective": "lambdarank",
            "metric": "ndcg",
            "ndcg_eval_at": [10],
            "verbosity": -1,
            "seed": args.seed,
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 127),
            "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 5, 200),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 1.0),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
            "bagging_freq": 1,
        }
        n_estimators = trial.suggest_int("n_estimators", 100, 2000)

        dtrain = lgb.Dataset(X_train, label=y_train, group=groups_train)
        dval = lgb.Dataset(X_val, label=y_val, group=groups_val, reference=dtrain)

        bst = lgb.train(
            params,
            dtrain,
            num_boost_round=n_estimators,
            valid_sets=[dval],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )

        preds = bst.predict(X_val, num_iteration=bst.best_iteration)
        score = mean_ndcg_for_groups(preds, groups_val, y_val, k=10)
        trial.report(score, 0)
        return score

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=args.n_trials)

    print("Best trial:")
    print(study.best_trial.params)

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    (ARTIFACT_DIR / "tuner_best.json").write_text(json.dumps(study.best_trial.params, indent=2))

    print(f"Tuning finished in {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
