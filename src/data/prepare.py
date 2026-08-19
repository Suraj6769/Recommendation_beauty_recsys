"""Turn raw interactions into a train/test dataset with stable integer indices.

Two decisions worth defending in the write-up:

1. k-core filtering (users and items both need >= k interactions). Recommenders
   cannot say anything useful about a user with one event, and leaving those rows
   in inflates the apparent difficulty without teaching the model anything.

2. Leave-one-out on a *chronological* split, not a random one. A random split lets
   the model see a user's future to predict their past, which quietly inflates every
   metric. The last interaction per user is held out; everything earlier is training.
"""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from ..config import DATA, PROCESSED_DIR, DataConfig


@dataclass
class Dataset:
    """Everything downstream code needs, with indices already resolved."""

    train: sp.csr_matrix          # (n_users, n_items) binary implicit feedback
    test_items: dict[int, int]    # user_idx -> held-out item_idx
    items: pd.DataFrame           # catalogue, row order == item_idx
    user_ids: np.ndarray          # user_idx -> original user_id
    item_ids: np.ndarray          # item_idx -> original item_id
    train_df: pd.DataFrame        # training interactions with idx columns

    @property
    def n_users(self) -> int:
        return self.train.shape[0]

    @property
    def n_items(self) -> int:
        return self.train.shape[1]

    def user_index(self, user_id: str) -> int | None:
        idx = np.searchsorted(self.user_ids, user_id)
        if idx < len(self.user_ids) and self.user_ids[idx] == user_id:
            return int(idx)
        return None

    def item_index(self, item_id: str) -> int | None:
        idx = np.searchsorted(self.item_ids, item_id)
        if idx < len(self.item_ids) and self.item_ids[idx] == item_id:
            return int(idx)
        return None

    def user_history(self, user_idx: int) -> np.ndarray:
        return self.train.indices[self.train.indptr[user_idx] : self.train.indptr[user_idx + 1]]

    def summary(self) -> dict:
        nnz = int(self.train.nnz)
        return {
            "n_users": self.n_users,
            "n_items": self.n_items,
            "n_train_interactions": nnz,
            "n_test_interactions": len(self.test_items),
            "density": round(nnz / (self.n_users * self.n_items), 6),
            "mean_interactions_per_user": round(nnz / self.n_users, 2),
            "mean_interactions_per_item": round(nnz / self.n_items, 2),
        }


def apply_kcore(
    df: pd.DataFrame,
    min_user: int,
    min_item: int,
    max_passes: int = 10,
) -> pd.DataFrame:
    """Iteratively drop light users and light items until the frame is stable."""
    for _ in range(max_passes):
        before = len(df)
        user_counts = df["user_id"].value_counts()
        df = df[df["user_id"].isin(user_counts[user_counts >= min_user].index)]
        item_counts = df["item_id"].value_counts()
        df = df[df["item_id"].isin(item_counts[item_counts >= min_item].index)]
        if len(df) == before:
            break
    return df.reset_index(drop=True)


def build_dataset(
    interactions: pd.DataFrame,
    items: pd.DataFrame,
    cfg: DataConfig = DATA,
) -> Dataset:
    df = interactions.copy()

    # Implicit feedback: only ratings at or above the threshold count as positive.
    # A one-star purchase is an interaction but it is not an endorsement.
    if "rating" in df.columns:
        df = df[df["rating"] >= cfg.positive_rating_threshold]

    df = df.drop_duplicates(subset=["user_id", "item_id"], keep="last")
    df = apply_kcore(df, cfg.min_user_interactions, cfg.min_item_interactions, cfg.max_kcore_passes)

    if df.empty:
        raise ValueError("k-core filtering removed every interaction; lower the thresholds")

    items = items[items["item_id"].isin(df["item_id"].unique())].copy()
    df = df[df["item_id"].isin(items["item_id"])]

    user_ids = np.sort(df["user_id"].unique())
    item_ids = np.sort(items["item_id"].unique())
    u_map = {u: i for i, u in enumerate(user_ids)}
    i_map = {it: i for i, it in enumerate(item_ids)}

    df["user_idx"] = df["user_id"].map(u_map).astype(np.int32)
    df["item_idx"] = df["item_id"].map(i_map).astype(np.int32)
    df = df.sort_values(["user_idx", "timestamp"]).reset_index(drop=True)

    items["item_idx"] = items["item_id"].map(i_map)
    items = items.sort_values("item_idx").reset_index(drop=True)

    # Chronological leave-one-out. Users with a single interaction stay entirely
    # in train — there is nothing to hold out without emptying their history.
    last_positions = df.groupby("user_idx").tail(1).index
    counts = df.groupby("user_idx").size()
    eligible = set(counts[counts >= 2].index)

    test_rows = df.loc[last_positions]
    test_rows = test_rows[test_rows["user_idx"].isin(eligible)]
    test_items = dict(zip(test_rows["user_idx"].astype(int), test_rows["item_idx"].astype(int)))

    train_df = df.drop(index=test_rows.index).reset_index(drop=True)

    train = sp.csr_matrix(
        (
            np.ones(len(train_df), dtype=np.float32),
            (train_df["user_idx"].to_numpy(), train_df["item_idx"].to_numpy()),
        ),
        shape=(len(user_ids), len(item_ids)),
    )
    train.sort_indices()

    return Dataset(
        train=train,
        test_items=test_items,
        items=items,
        user_ids=user_ids,
        item_ids=item_ids,
        train_df=train_df,
    )


def save_dataset(ds: Dataset, out_dir: Path = PROCESSED_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    sp.save_npz(out_dir / "train.npz", ds.train)
    ds.items.to_parquet(out_dir / "items.parquet", index=False)
    ds.train_df.to_parquet(out_dir / "train_interactions.parquet", index=False)
    with open(out_dir / "index.pkl", "wb") as fh:
        pickle.dump(
            {"user_ids": ds.user_ids, "item_ids": ds.item_ids, "test_items": ds.test_items},
            fh,
        )
    (out_dir / "data_card.json").write_text(json.dumps(ds.summary(), indent=2))


def load_dataset(out_dir: Path = PROCESSED_DIR) -> Dataset:
    train = sp.load_npz(out_dir / "train.npz").tocsr()
    items = pd.read_parquet(out_dir / "items.parquet")
    train_df = pd.read_parquet(out_dir / "train_interactions.parquet")
    with open(out_dir / "index.pkl", "rb") as fh:
        idx = pickle.load(fh)
    return Dataset(
        train=train,
        test_items=idx["test_items"],
        items=items,
        user_ids=idx["user_ids"],
        item_ids=idx["item_ids"],
        train_df=train_df,
    )
