"""Synthetic beauty catalogue + interaction log.

The real target dataset is Amazon Reviews 2023 (Beauty_and_Personal_Care). That is
several GB, so the repo ships a synthetic generator instead: it produces the same
schema with genuine latent structure, which means collaborative filtering has
something real to find and the evaluation numbers are meaningful rather than noise.

Latent structure baked in on purpose:
  - Users have a taste vector over categories, a brand affinity, and a price band.
  - Complement pairs exist (cleanser -> moisturiser, foundation -> setting spray)
    so the substitute-vs-complement failure mode is reproducible.
  - Shade variants of the same product exist, so the shade-blindness failure mode
    is reproducible.
  - Popularity follows a long tail, so popularity bias is reproducible.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CATEGORIES = {
    "Skincare": ["Cleanser", "Serum", "Moisturiser", "Sunscreen", "Face Mask"],
    "Makeup": ["Foundation", "Lipstick", "Mascara", "Kajal", "Blush"],
    "Haircare": ["Shampoo", "Conditioner", "Hair Oil", "Hair Serum"],
    "Fragrance": ["Perfume", "Deodorant", "Body Mist"],
    "Bath & Body": ["Body Lotion", "Body Wash", "Hand Cream"],
}

BRANDS = [
    "Lakme", "Maybelline", "Nykaa Cosmetics", "Sugar", "Mamaearth", "Plum",
    "The Ordinary", "Minimalist", "Dot & Key", "Cetaphil", "Neutrogena",
    "L'Oreal Paris", "Garnier", "Biotique", "Forest Essentials", "Kama Ayurveda",
    "MAC", "Colorbar", "Faces Canada", "Wow Skin Science", "Pilgrim", "Deconstruct",
]

# Shade names used to create near-identical text descriptions with different shades.
SHADES = [
    "110 Porcelain", "150 Ivory", "220 Natural Beige", "310 Warm Sand",
    "400 Golden Caramel", "500 Deep Espresso", "560 Rich Cocoa",
]

INGREDIENTS = [
    "niacinamide", "hyaluronic acid", "vitamin C", "salicylic acid", "retinol",
    "ceramides", "squalane", "argan oil", "tea tree", "aloe vera", "peptides",
    "glycolic acid", "shea butter", "rosehip", "green tea", "zinc oxide",
]

CONCERNS = [
    "acne-prone skin", "dull skin", "dry skin", "oily skin", "sensitive skin",
    "pigmentation", "fine lines", "hair fall", "frizz", "dandruff",
]

# (source sub-category, complement sub-category) — what a shopper actually wants next.
COMPLEMENTS = [
    ("Cleanser", "Moisturiser"),
    ("Serum", "Sunscreen"),
    ("Foundation", "Blush"),
    ("Lipstick", "Kajal"),
    ("Shampoo", "Conditioner"),
    ("Hair Oil", "Shampoo"),
    ("Body Wash", "Body Lotion"),
]


def _make_catalogue(rng: np.random.Generator, n_items: int) -> pd.DataFrame:
    rows = []
    flat = [(c, s) for c, subs in CATEGORIES.items() for s in subs]

    for i in range(n_items):
        category, sub = flat[rng.integers(len(flat))]
        brand = BRANDS[rng.integers(len(BRANDS))]
        ingredient = INGREDIENTS[rng.integers(len(INGREDIENTS))]
        concern = CONCERNS[rng.integers(len(CONCERNS))]

        # Roughly one in eight makeup items is a shade variant of a base product.
        shade = None
        if sub in ("Foundation", "Lipstick", "Blush") and rng.random() < 0.55:
            shade = SHADES[rng.integers(len(SHADES))]

        base_name = f"{brand} {ingredient.title()} {sub}"
        title = f"{base_name} - {shade}" if shade else base_name

        price = float(np.round(np.exp(rng.normal(6.2, 0.65)), 0))
        price = float(np.clip(price, 99, 5999))

        description = (
            f"{title}. Formulated with {ingredient} for {concern}. "
            f"Dermatologically tested {sub.lower()} from {brand}. "
            f"Suitable for daily use. Cruelty free and paraben free."
        )

        rows.append(
            {
                "item_id": f"B{i:06d}",
                "title": title,
                "brand": brand,
                "category": category,
                "sub_category": sub,
                "shade": shade or "",
                "price": price,
                "avg_rating": float(np.round(np.clip(rng.normal(4.1, 0.45), 1.0, 5.0), 1)),
                "description": description,
                "image_url": "",
            }
        )
    return pd.DataFrame(rows)


def _price_band(price: float) -> int:
    if price < 350:
        return 0
    if price < 900:
        return 1
    if price < 2000:
        return 2
    return 3


def generate(
    n_users: int = 4000,
    n_items: int = 3000,
    avg_interactions: int = 22,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (interactions, items). Interactions have user_id, item_id, rating, timestamp."""
    rng = np.random.default_rng(seed)
    items = _make_catalogue(rng, n_items)

    sub_names = sorted(items["sub_category"].unique())
    sub_index = {s: i for i, s in enumerate(sub_names)}
    item_sub = items["sub_category"].map(sub_index).to_numpy()
    item_brand = items["brand"].astype("category").cat.codes.to_numpy()
    item_band = items["price"].map(_price_band).to_numpy()
    n_brands = int(item_brand.max()) + 1

    complement_map = {sub_index[a]: sub_index[b] for a, b in COMPLEMENTS if a in sub_index and b in sub_index}

    # Long-tail item popularity: a few hero SKUs, a very long tail.
    item_pop = rng.pareto(1.1, n_items) + 0.05
    item_pop = item_pop / item_pop.sum()

    start_ts = pd.Timestamp("2023-01-01").value // 10**9
    end_ts = pd.Timestamp("2025-12-31").value // 10**9

    records = []
    for u in range(n_users):
        # Taste over sub-categories: concentrated, not uniform.
        taste = rng.dirichlet(np.full(len(sub_names), 0.25))
        fav_brands = rng.choice(n_brands, size=rng.integers(1, 4), replace=False)
        brand_bonus = np.isin(item_brand, fav_brands).astype(float) * 0.9
        band_pref = rng.integers(0, 4)
        band_bonus = -0.35 * np.abs(item_band - band_pref)

        # Blend personal taste with global popularity — real users do both.
        pop_weight = float(np.clip(rng.normal(0.35, 0.15), 0.05, 0.8))
        score = (
            np.log(taste[item_sub] + 1e-9)
            + brand_bonus
            + band_bonus
            + pop_weight * np.log(item_pop * n_items + 1e-9)
        )
        probs = np.exp(score - score.max())
        probs /= probs.sum()

        n = int(np.clip(rng.poisson(avg_interactions), 3, 80))
        chosen = rng.choice(n_items, size=min(n, n_items), replace=False, p=probs)

        # Complement follow-ups: after buying X, sometimes buy its complement.
        extra = []
        for it in chosen:
            comp = complement_map.get(int(item_sub[it]))
            if comp is not None and rng.random() < 0.30:
                pool = np.where(item_sub == comp)[0]
                if len(pool):
                    extra.append(int(rng.choice(pool)))
        chosen = np.unique(np.concatenate([chosen, np.array(extra, dtype=int)])) if extra else chosen

        ts = np.sort(rng.integers(start_ts, end_ts, size=len(chosen)))
        for it, t in zip(chosen, ts):
            # Ratings skew high, as they do on every real e-commerce site.
            rating = float(np.clip(np.round(rng.normal(4.3, 0.9)), 1, 5))
            records.append((f"U{u:06d}", items.at[int(it), "item_id"], rating, int(t)))

    interactions = pd.DataFrame(records, columns=["user_id", "item_id", "rating", "timestamp"])
    return interactions, items


if __name__ == "__main__":
    inter, items = generate()
    print(f"users={inter.user_id.nunique():,}  items={items.shape[0]:,}  interactions={len(inter):,}")
    print(f"density={len(inter) / (inter.user_id.nunique() * items.shape[0]):.5f}")
