"""Request and response models. Typed so the docs at /docs are usable on their own."""

from __future__ import annotations

from pydantic import BaseModel, Field


class RecommendRequest(BaseModel):
    user_id: str | None = Field(None, description="Existing user. Omit for cold start.")
    seed_item_ids: list[str] = Field(
        default_factory=list,
        description="Onboarding picks. Used when user_id is unknown or absent.",
    )
    k: int = Field(12, ge=1, le=50)
    strategy: str = Field("hybrid", description="hybrid | ease | als | content | popularity | item_knn")
    mmr_lambda: float | None = Field(
        None, ge=0.0, le=1.0,
        description="1.0 = pure relevance, 0.0 = pure diversity. Defaults to config.",
    )
    explain: bool = True


class Reason(BaseModel):
    primary_reason: str
    supporting_reasons: list[str] = Field(default_factory=list)
    anchor_item: str | None = None
    evidence: list[dict] = Field(default_factory=list)


class Recommendation(BaseModel):
    item_id: str
    title: str
    brand: str
    category: str
    sub_category: str
    price: float
    avg_rating: float
    image_url: str = ""
    rank: int
    score: float
    reason: Reason | dict


class RecommendResponse(BaseModel):
    user_id: str | None
    strategy: str
    cold_start: bool
    used_seed_items: list[str] = Field(default_factory=list)
    mmr_lambda: float
    n_candidates: int
    latency_ms: float
    recommendations: list[Recommendation]


class SimilarResponse(BaseModel):
    item_id: str
    found: bool
    anchor: dict | None = None
    similar: list[Recommendation] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: str
    n_users: int
    n_items: int
    strategies: list[str]
    ranker_loaded: bool
