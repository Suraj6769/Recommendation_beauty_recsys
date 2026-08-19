# Glow — a beauty e-commerce recommendation engine

A two-stage recommender for beauty and personal care: multi-source retrieval, a
learned ranker, diversity re-ranking, and a per-item explanation derived from the
ranker's own feature attributions.

**Live demo:** https://recommendation-beauty-recsys.onrender.com/
**API docs:** https://recommendation-beauty-recsys.onrender.com/docs
**Health check:** https://recommendation-beauty-recsys.onrender.com/api/health

---

## Run it

```bash
pip install -r requirements.txt
python scripts/build_artifacts.py --source synthetic   # ~2 min, trains and evaluates
uvicorn src.api.main:app --port 8000
# open http://localhost:8000
```

Or `make install && make build && make serve`. Or `docker build -t glow . && docker run -p 8000:8000 glow`.

The repo ships a synthetic catalogue generator, so it runs with no download. To use
the real dataset, drop the two Amazon Reviews 2023 beauty files into `data/raw/` and
run `make build-amazon` — nothing else changes.

```bash
pytest -q     # 40 tests
```

---

## What it does

A shopper opens the storefront and gets a personalised feed. Every card has a
**Why this?** control that opens the actual reasons the ranking model used, with the
feature attributions behind them. A strategy switcher swaps between the hybrid and
each individual model on the same shopper, and a slider moves the feed between
relevance and diversity in real time.

A brand-new visitor with no history picks a few products and gets a feed immediately —
cold start goes through the content tower, which needs no interaction data at all.

---

## Results

Every number comes from one shared harness (`src/eval/evaluator.py`) on one
chronological leave-one-out split, so the models are directly comparable.

| Model | Recall@10 | NDCG@10 | MAP@10 | Coverage | Personalisation | p95 ms |
|---|---|---|---|---|---|---|
| random | 0.0042 | 0.0017 | 0.0009 | 0.988 | 0.998 | 0.04 |
| popularity | 0.0783 | 0.0413 | 0.0298 | **0.005** | **0.084** | 0.03 |
| item_knn | 0.0383 | 0.0179 | 0.0118 | 0.306 | 0.904 | 0.20 |
| content | 0.0225 | 0.0107 | 0.0071 | 0.954 | 0.997 | 0.10 |
| als | 0.0325 | 0.0177 | 0.0131 | 0.421 | 0.985 | 0.04 |
| ease | 0.0342 | 0.0172 | 0.0121 | 0.304 | 0.931 | 0.07 |
| **hybrid** | **0.1200** | **0.0685** | **0.0527** | 0.176 | 0.936 | 17.0 |

_4,000 users · 2,597 items · 1,200 evaluation users._

The hybrid is about 1.5× popularity on accuracy and 1.7× on NDCG. The more
interesting row is **popularity**: it scores well on accuracy while covering 0.5% of the catalogue
and personalising almost nothing. Everybody sees the same page. That is why this
project reports coverage, novelty and personalisation next to accuracy — a model
optimised on NDCG alone converges on a bestseller list, which looks fine offline and
underperforms online.

Numbers regenerate on every build into `docs/EVALUATION.md`.

---

## How it works

```
                    ┌─────────┐  ┌─────────┐  ┌─────────┐  ┌─────────┐
   retrieval        │  EASE   │  │   ALS   │  │ Content │  │ Popular │
   (~200 each)      └────┬────┘  └────┬────┘  └────┬────┘  └────┬────┘
                         └────────────┴────────────┴────────────┘
                                        │
                              candidate pool (~500)
                                        │
   ranking            LightGBM LambdaRank over 18 features
                                        │
   diversity          MMR re-rank + brand cap (max 2 per brand)
                                        │
   delivery           ranked feed + per-item explanation
```

Cheap retrieval, expensive ranking. This is the shape production recommenders
actually take, and it exists because scoring a full catalogue with a learned ranker
does not fit in a request budget.

Each retrieval source covers a different failure of the others:

| Source | Strength | Blind spot |
|---|---|---|
| EASE | strongest collaborative signal | items with no interactions |
| ALS | generalises on sparse users | weaker on the head |
| Content | reaches brand-new SKUs | shade-blind (see limitations) |
| Popularity | never returns nothing | not personalised at all |

Full detail in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## Key design decisions

**EASE as the primary collaborative model.** A closed-form linear autoencoder with
one hyperparameter, no gradient descent, no epochs. It trains in a second and holds
its own against far heavier models. It also inverts a dense `n_items × n_items`
matrix, so it stops being practical past ~30k items — the code raises `MemoryError`
rather than silently thrashing, and the fallback is documented.

**ALS written directly instead of importing `implicit`.** About sixty lines, and it
removes a compiled dependency that complicates free-tier deployment.

**TF-IDF + SVD as the default content tower, not sentence-transformers.** It installs
anywhere, trains in seconds, and on short keyword-dense product text it is
competitive. `MODEL.content_backend = "sbert"` swaps in MiniLM when the target can
afford it; the interface is identical.

**Template explanations, not LLM-generated ones.** Templates are grounded in the
feature values, so they cannot claim a reason the model did not use. An LLM writing
free text over the same features would read better and occasionally lie.

**A second model fit to train the ranker.** The base models used to build ranker
training data are refit on a reduced matrix with each user's last training
interaction removed — that interaction becomes the label. Fitting on the full matrix
would mean the base models already encode the label, and the ranker would learn to
trust them more than it should. This doubles build time and is worth it.

**The frontend is served from the API origin.** One deploy, one URL, no CORS setup.

---

## Assumptions

- Implicit feedback. A purchase with a rating below 4 is dropped rather than treated
  as positive — a one-star purchase is an interaction, not an endorsement.
- 5-core filtering on users and items. Nothing useful can be said about a user with
  one event.
- No session or browsing signals. The dataset has purchases only, so there is no
  add-to-cart, dwell time, or click data to learn from.
- Prices are static and inventory is infinite. There is no stock or margin constraint.

---

## Known limitations

Covered with reproducible examples in [`docs/TEST_CASES.md`](docs/TEST_CASES.md).
The short version:

1. **Substitute/complement confusion.** Ask for a feed after a foundation purchase
   and you get more foundations. Co-occurrence cannot distinguish "similar to" from
   "goes with". This reproduces live in the demo.
2. **Shade blindness.** `Foundation - 220 Natural Beige` and `Foundation - 500 Deep
   Espresso` share almost every token, so the content model places them next to each
   other despite being unusable substitutes.
3. **Popularity leans hard on the ranker.** `pop_score` is the single largest feature
   by gain. The explanation layer compensates by promoting personalised reasons, but
   the underlying ranking bias is real.
4. **No feedback loop.** The model never learns from what it recommended. Offline
   metrics measure whether it reproduces what users did, not whether a different
   recommendation would have done better.
5. **EASE does not scale past ~30k items** without sharding.
6. **Cold *item* start is only partly solved.** The content path can retrieve a new
   SKU, but the ranker still buries it because every popularity feature is zero.

---

## Repository layout

```
src/
  config.py              every tunable, in one place
  data/       synthetic.py  amazon.py  prepare.py
  models/     popularity  item_knn  ease  als  content  (+ random)
  ranker/     features.py  lgbm_ranker.py  explain.py
  pipeline/   candidates.py  rerank.py  service.py
  eval/       metrics.py  evaluator.py
  api/        main.py  schemas.py
frontend/index.html      single-file storefront, no build step
scripts/build_artifacts.py   raw data -> trained -> evaluated, one command
tests/test_recsys.py     40 tests
docs/       ARCHITECTURE.md  EVALUATION.md  TEST_CASES.md  COMPARISON.md
```

## Docs

- [Architecture](docs/ARCHITECTURE.md) — components, data flow, serving path
- [Evaluation](docs/EVALUATION.md) — protocol, full results, caveats (auto-generated)
- [Test cases](docs/TEST_CASES.md) — successes and failures, both reproducible
- [Comparison](docs/COMPARISON.md) — benchmarked against Nykaa
