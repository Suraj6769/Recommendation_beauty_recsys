"""Explanations.

The brief asks evaluators to be able to see *why* something was recommended, so
this is a first-class module rather than a string appended at the end.

How it works: the ranker exposes per-feature contributions for each candidate. The
strongest positive contributor picks a template, and the template is filled with the
specific evidence behind it — the actual item from the user's history that drove the
collaborative score, the actual brand they keep buying, the actual price band.

Deliberately template-based rather than LLM-generated. Templates are grounded in the
feature values, so they cannot claim a reason the model did not use. An LLM writing
free text over the same features would read better and occasionally lie, which is the
wrong trade for an explanation surface.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .features import FEATURE_NAMES

_TEMPLATES = {
    "ease_score": "Shoppers who bought {anchor} usually buy this next",
    "ease_rank": "Strongly co-purchased with {anchor}",
    "als_score": "Matches the taste pattern in your recent picks",
    "als_rank": "Close to your overall preference profile",
    "content_score": "Similar ingredients and category to {anchor}",
    "content_rank": "Reads like {anchor}, which you picked",
    "pop_score": "Trending in {category} right now",
    "pop_rank": "One of the most-bought items in {category}",
    "n_sources": "Every one of our models surfaced this for you",
    "item_pop_log": "A consistent bestseller in {category}",
    "item_avg_rating": "Rated {rating} by other shoppers",
    "item_price_log": "Priced in the range you usually shop",
    "brand_affinity": "You keep coming back to {brand}",
    "category_affinity": "You shop {category} often",
    "subcat_affinity": "You have bought {subcat} before",
    "price_band_gap": "Priced in the range you usually shop",
    "user_history_len": "Based on your full purchase history",
    "user_brand_entropy": "You like exploring across brands",
}

_FALLBACK = "Picked for you based on your history"

# Popularity is usually the single largest contributor, because popular items really
# are more likely to be bought. But "trending right now" is the least useful thing we
# can tell a shopper — it explains the catalogue, not them. So features are tiered:
# a personalised reason wins whenever its contribution is at least PERSONAL_MARGIN of
# the top contributor's. The generic reason stays available as a fallback, and the raw
# attributions are still returned in `evidence` so nothing is hidden.
_PERSONAL_FEATURES = {
    "ease_score", "ease_rank", "als_score", "als_rank",
    "content_score", "content_rank",
    "brand_affinity", "category_affinity", "subcat_affinity",
    "price_band_gap", "n_sources",
}
PERSONAL_MARGIN = 0.25


class Explainer:
    def __init__(self, items: pd.DataFrame, feature_names: list[str] | None = None):
        self.items = items
        self.feature_names = feature_names or list(FEATURE_NAMES)
        self._titles = items["title"].to_numpy()
        self._brands = items["brand"].to_numpy()
        self._categories = items["category"].to_numpy()
        self._subcats = items["sub_category"].to_numpy()
        self._ratings = items["avg_rating"].to_numpy()

    def _anchor(self, candidate: int, history: np.ndarray, models: dict) -> str | None:
        """The single item in the user's history most responsible for this candidate."""
        if history.size == 0:
            return None
        best_item, best_score = None, -np.inf
        for key in ("ease", "content"):
            model = models.get(key)
            if model is None or not hasattr(model, "similar_items"):
                continue
            try:
                if key == "ease" and getattr(model, "B_", None) is not None:
                    weights = model.B_[history, candidate]
                elif key == "content" and getattr(model, "embeddings_", None) is not None:
                    weights = model.embeddings_[history] @ model.embeddings_[candidate]
                else:
                    continue
            except (IndexError, TypeError):
                continue
            j = int(np.argmax(weights))
            if float(weights[j]) > best_score:
                best_score, best_item = float(weights[j]), int(history[j])
        return self._titles[best_item] if best_item is not None else None

    def explain(
        self,
        candidate: int,
        contribution_row: np.ndarray,
        history: np.ndarray,
        models: dict,
        profile: dict | None = None,
        top_n: int = 3,
    ) -> dict:
        """Return a primary reason string plus the ranked evidence behind it."""
        contribs = np.asarray(contribution_row[: len(self.feature_names)], dtype=float)
        order = np.argsort(-contribs)

        anchor = self._anchor(candidate, history, models)
        fields = {
            "anchor": anchor or "your recent picks",
            "brand": self._brands[candidate],
            "category": self._categories[candidate],
            "subcat": self._subcats[candidate],
            "rating": f"{self._ratings[candidate]:.1f}",
        }

        positive = [int(j) for j in order if contribs[j] > 0][: max(top_n * 3, 8)]
        evidence = [
            {"feature": self.feature_names[j], "contribution": round(float(contribs[j]), 4)}
            for j in positive
        ]

        # Promote personalised features that are within PERSONAL_MARGIN of the top
        # contributor, so the headline reason says something about this shopper.
        top_value = float(contribs[positive[0]]) if positive else 0.0
        threshold = top_value * PERSONAL_MARGIN
        personal = [j for j in positive if self.feature_names[j] in _PERSONAL_FEATURES and contribs[j] >= threshold]
        generic = [j for j in positive if j not in personal]
        ordered_features = personal + generic

        reasons = []
        for j in ordered_features:
            template = _TEMPLATES.get(self.feature_names[j])
            if not template:
                continue
            # Skip anchor templates when there is no real anchor to name.
            if "{anchor}" in template and anchor is None:
                continue
            text = template.format(**fields)
            if text not in reasons:
                reasons.append(text)
            if len(reasons) >= top_n:
                break

        return {
            "primary_reason": reasons[0] if reasons else _FALLBACK,
            "supporting_reasons": reasons[1:top_n],
            "anchor_item": anchor,
            "evidence": evidence[:top_n],
        }
