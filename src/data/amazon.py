"""Adapter for the real dataset: Amazon Reviews 2023, Beauty_and_Personal_Care.

Source: https://amazon-reviews-2023.github.io/ (McAuley Lab, UCSD)

Two files are needed:
  Beauty_and_Personal_Care.jsonl.gz         -- reviews (the interaction log)
  meta_Beauty_and_Personal_Care.jsonl.gz    -- item metadata (the catalogue)

Drop both into data/raw/ and run:
    python scripts/build_artifacts.py --source amazon --max-rows 3000000

Everything downstream is schema-agnostic: this module's only job is to emit the
same two frames the synthetic generator emits, so swapping datasets touches
nothing else in the codebase.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pandas as pd

from ..config import RAW_DIR

REVIEWS_FILE = "Beauty_and_Personal_Care.jsonl.gz"
META_FILE = "meta_Beauty_and_Personal_Care.jsonl.gz"


def _iter_jsonl_gz(path: Path, max_rows: int | None = None):
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for n, line in enumerate(fh):
            if max_rows is not None and n >= max_rows:
                break
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def load_reviews(path: Path | None = None, max_rows: int | None = None) -> pd.DataFrame:
    path = path or (RAW_DIR / REVIEWS_FILE)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download it from https://amazon-reviews-2023.github.io/ "
            "or run with --source synthetic."
        )
    rows = []
    for rec in _iter_jsonl_gz(path, max_rows):
        uid, iid = rec.get("user_id"), rec.get("parent_asin") or rec.get("asin")
        if not uid or not iid:
            continue
        rows.append(
            {
                "user_id": uid,
                "item_id": iid,
                "rating": float(rec.get("rating", 0.0)),
                # Amazon timestamps are milliseconds.
                "timestamp": int(rec.get("timestamp", 0)) // 1000,
            }
        )
    return pd.DataFrame(rows)


def _first_price(rec: dict) -> float:
    raw = rec.get("price")
    if isinstance(raw, (int, float)):
        return float(raw)
    if isinstance(raw, str):
        cleaned = raw.replace("$", "").replace(",", "").strip()
        try:
            return float(cleaned.split()[0])
        except (ValueError, IndexError):
            return 0.0
    return 0.0


def _first_image(rec: dict) -> str:
    images = rec.get("images") or []
    if isinstance(images, list) and images:
        first = images[0]
        if isinstance(first, dict):
            return first.get("large") or first.get("thumb") or ""
    return ""


def load_metadata(path: Path | None = None, max_rows: int | None = None) -> pd.DataFrame:
    path = path or (RAW_DIR / META_FILE)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. See module docstring.")
    rows = []
    for rec in _iter_jsonl_gz(path, max_rows):
        iid = rec.get("parent_asin") or rec.get("asin")
        if not iid:
            continue
        cats = rec.get("categories") or []
        features = rec.get("features") or []
        desc = rec.get("description") or []
        description = " ".join(str(x) for x in (features + desc))[:1200]
        rows.append(
            {
                "item_id": iid,
                "title": (rec.get("title") or "").strip()[:200],
                "brand": (rec.get("store") or "Unknown").strip()[:80],
                "category": cats[0] if len(cats) > 0 else "Beauty",
                "sub_category": cats[-1] if len(cats) > 1 else "General",
                "shade": "",
                "price": _first_price(rec),
                "avg_rating": float(rec.get("average_rating") or 0.0),
                "description": description,
                "image_url": _first_image(rec),
            }
        )
    return pd.DataFrame(rows).drop_duplicates(subset=["item_id"])


def load(max_rows: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    reviews = load_reviews(max_rows=max_rows)
    meta = load_metadata()
    meta = meta[meta["item_id"].isin(reviews["item_id"].unique())]
    reviews = reviews[reviews["item_id"].isin(meta["item_id"])]
    return reviews.reset_index(drop=True), meta.reset_index(drop=True)
