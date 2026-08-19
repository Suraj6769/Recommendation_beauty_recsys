"""FastAPI service.

Artifacts load once at startup and stay in memory; no request path touches training
code or a database. That is what keeps p95 in the tens of milliseconds and lets the
whole thing sit on a free-tier container.

The storefront is served from the same origin as the API. One deploy, no CORS setup,
one URL for evaluators — worth more here than the flexibility of a separate frontend.
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from ..config import ARTIFACT_DIR, FRONTEND_DIR
from ..pipeline.service import STRATEGIES, RecommendationService
from .schemas import HealthResponse, RecommendRequest, RecommendResponse, SimilarResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("recsys")

state: dict = {"service": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    t0 = time.perf_counter()
    try:
        state["service"] = RecommendationService.load(ARTIFACT_DIR)
        svc = state["service"]
        log.info(
            "artifacts loaded in %.1fs (%d users, %d items, ranker=%s)",
            time.perf_counter() - t0, svc.ds.n_users, svc.ds.n_items, svc.ranker is not None,
        )
    except FileNotFoundError:
        log.error("no artifacts found. run: python scripts/build_artifacts.py --source synthetic")
        state["service"] = None
    yield
    state.clear()


app = FastAPI(
    title="Beauty recommendation engine",
    version="1.0.0",
    description=(
        "Two-stage recommender: multi-source retrieval, LightGBM LambdaRank, "
        "MMR diversity, and a per-item explanation derived from feature attributions."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_service() -> RecommendationService:
    svc = state.get("service")
    if svc is None:
        raise HTTPException(
            status_code=503,
            detail="Artifacts are not built. Run scripts/build_artifacts.py, then restart.",
        )
    return svc


@app.get("/api/health", response_model=HealthResponse)
def health():
    svc = state.get("service")
    if svc is None:
        return JSONResponse(
            status_code=503,
            content={"status": "artifacts missing", "n_users": 0, "n_items": 0,
                     "strategies": [], "ranker_loaded": False},
        )
    return HealthResponse(
        status="ok",
        n_users=svc.ds.n_users,
        n_items=svc.ds.n_items,
        strategies=list(STRATEGIES),
        ranker_loaded=svc.ranker is not None,
    )


@app.get("/api/users")
def sample_users(n: int = Query(12, ge=1, le=60)):
    """A few user ids with enough history to demo, so evaluators are not guessing."""
    return {"users": get_service().sample_users(n)}


@app.get("/api/users/{user_id}/history")
def user_history(user_id: str, limit: int = Query(12, ge=1, le=60)):
    svc = get_service()
    history = svc.history_payload(user_id, limit)
    if not history and svc.ds.user_index(user_id) is None:
        raise HTTPException(status_code=404, detail=f"unknown user '{user_id}'")
    return {"user_id": user_id, "history": history}


@app.post("/api/recommend", response_model=RecommendResponse)
def recommend(req: RecommendRequest):
    svc = get_service()
    if req.strategy not in STRATEGIES:
        raise HTTPException(
            status_code=400,
            detail=f"unknown strategy '{req.strategy}'. available: {list(STRATEGIES)}",
        )
    if req.user_id and svc.ds.user_index(req.user_id) is None and not req.seed_item_ids:
        raise HTTPException(
            status_code=404,
            detail=f"unknown user '{req.user_id}'. Pass seed_item_ids to get a cold-start feed.",
        )
    return svc.recommend(
        user_id=req.user_id,
        seed_item_ids=req.seed_item_ids,
        k=req.k,
        strategy=req.strategy,
        mmr_lambda=req.mmr_lambda,
        explain=req.explain,
    )


@app.get("/api/items/{item_id}/similar", response_model=SimilarResponse)
def similar(item_id: str, k: int = Query(8, ge=1, le=30), source: str = "ease"):
    result = get_service().similar_items(item_id, k=k, source=source)
    if not result["found"]:
        raise HTTPException(status_code=404, detail=f"unknown item '{item_id}'")
    return result


@app.get("/api/items/search")
def search(q: str = Query(..., min_length=1), limit: int = Query(20, ge=1, le=60)):
    return {"query": q, "results": get_service().search(q, limit)}


@app.get("/api/onboarding")
def onboarding(n: int = Query(24, ge=6, le=60)):
    """Popular, category-spread items for the cold-start picker."""
    svc = get_service()
    items = svc.ds.items
    picks = []
    per_category = max(1, n // max(items["category"].nunique(), 1))
    for _, group in items.groupby("category"):
        idx = svc.store.pop_log[group.index.to_numpy()]
        order = group.index.to_numpy()[idx.argsort()[::-1][:per_category]]
        picks.extend(int(i) for i in order)
    return {"items": [svc.item_payload(i) for i in picks[:n]]}


@app.get("/api/metrics")
def metrics():
    """The evaluation table, so the numbers in the README are checkable live."""
    import json

    path = ARTIFACT_DIR / "evaluation.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="no evaluation.json; run build_artifacts.py")
    importance_path = ARTIFACT_DIR / "feature_importance.json"
    return {
        "results": json.loads(path.read_text()),
        "feature_importance": json.loads(importance_path.read_text()) if importance_path.exists() else {},
    }


# --- static storefront (mounted last so /api/* wins) --------------------------

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        index_path = Path(FRONTEND_DIR) / "index.html"
        if not index_path.exists():
            return JSONResponse({"detail": "frontend/index.html missing"}, status_code=404)
        return FileResponse(index_path)
