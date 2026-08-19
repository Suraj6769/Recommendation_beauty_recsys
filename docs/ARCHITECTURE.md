# Architecture

## Problem statement

A beauty catalogue has tens of thousands of SKUs and a shopper will look at maybe
twenty. Search only helps someone who already knows what they want. The recommender's
job is to fill the gap: given what a shopper has bought before — or nothing at all —
produce a ranked feed that is relevant, varied, and explainable.

Three constraints shape everything below:

1. **Latency.** A feed is on the critical render path. Scoring a full catalogue with
   a learned ranker does not fit in the budget.
2. **Sparsity.** Most shoppers have a handful of purchases. Most items have a handful
   of buyers. Any single model has a regime where it fails.
3. **Explainability.** A recommendation a shopper cannot understand is one they will
   not trust, and one the team cannot debug.

---

## The two-stage shape

```
   retrieval        EASE      ALS      Content     Popularity
   ~200 each         │         │          │            │
                     └─────────┴──────────┴────────────┘
                                    │
                         candidate pool (~500)
                                    │
   ranking          LightGBM LambdaRank, 18 features
                                    │
   diversity        MMR re-rank -> brand cap -> top k
                                    │
   delivery         feed + per-item explanation
```

Stage one optimises **recall** — pull a few hundred plausible items cheaply. Stage two
optimises **precision** — sort them properly with a model too expensive to run over
the whole catalogue. This is the standard production shape (YouTube, Instagram,
Amazon all run variants of it) and the reason is arithmetic: a ranker that costs 50µs
per item is fine on 500 candidates and impossible on 500,000.

---

## Components

### Data layer — `src/data/`

| Module | Role |
|---|---|
| `synthetic.py` | Generates a beauty catalogue with real latent structure so the repo runs with no download |
| `amazon.py` | Maps Amazon Reviews 2023 (Beauty_and_Personal_Care) into the same schema |
| `prepare.py` | k-core filtering, chronological split, sparse matrix construction |

The synthetic generator is not filler. It bakes in the structure the system needs to
be tested against: latent taste vectors, brand affinity, price bands, a long-tail
popularity distribution, complement pairs (cleanser → moisturiser), and shade variants
of the same base product. The last two exist specifically so the substitute/complement
and shade-blindness failure modes are reproducible on demand.

**The split.** Chronological leave-one-out: each user's most recent interaction is
held out, everything earlier is training. A random split lets a model see a user's
future to predict their past, which quietly inflates every metric. `Dataset` carries
stable integer indices so no downstream module handles string IDs.

### Retrieval — `src/models/`, `src/pipeline/candidates.py`

| Model | Method | Notes |
|---|---|---|
| `popularity` | time-decayed counts, log-damped | 90-day half-life; the safety net |
| `item_knn` | shrunk cosine co-occurrence, top-100 neighbours | powers the similar-items rail |
| `ease` | closed-form linear autoencoder | one hyperparameter, no training loop |
| `als` | implicit-feedback matrix factorisation | written directly in numpy |
| `content` | TF-IDF → SVD, 128 dims | the only path to a zero-interaction item |

Candidate generation unions the top-N from each source, drops anything already in the
user's history, and trims to the pool budget by **agreement** — how many independent
sources retrieved the same item. Agreement turns out to be a strong feature in its
own right (`n_sources` ranks third by gain).

Cold start is not a separate code path. `generate()` takes an optional `seed_items`
argument, and content and item-item both work from an arbitrary item set, so an
onboarding pick list flows through the same machinery as a full purchase history.

### Ranking — `src/ranker/`

LightGBM with a `lambdarank` objective over 18 features in four groups:

- **retrieval** — score and rank from each source, plus source agreement
- **item** — popularity, average rating, price
- **affinity** — share of history matching the candidate's brand, category,
  sub-category, and price band
- **context** — history length and brand entropy, which let the model learn to lean
  on content for sparse users and collaborative for dense ones

Training groups are one positive plus twelve sampled negatives, **drawn from the same
candidate pool the serving path produces**. Random negatives would be trivially
separable; the ranker's real job is separating good candidates from merely plausible
ones.

**Leakage control.** The base models used to build ranker training data are refit on a
reduced matrix with each user's last training interaction removed; that interaction
becomes the label. Fitting on the full matrix would mean the retrieval scores already
encode the label. This is the single most important correctness detail in the project
and it doubles build time.

### Diversity and rules — `src/pipeline/rerank.py`

A ranker optimising NDCG will happily return ten near-identical foundations, because
if one is relevant they all are. Great offline score, terrible page.

**MMR** picks greedily, discounting each candidate by its similarity to what is
already selected:

```
MMR(i) = λ · relevance(i) − (1 − λ) · max_sim(i, selected)
```

λ is exposed in the UI so evaluators can watch the trade-off happen rather than read
a claim that the knob exists.

**Brand cap.** At most two items per brand per feed. A page that is eight products
from one brand looks like a paid placement whether or not it was one. If the cap
would leave the feed short, it backfills — a full page matters more than a strict rule.

### Explanations — `src/ranker/explain.py`

The ranker exposes per-feature contributions per candidate. The strongest contributor
selects a template; the template is filled with the specific evidence behind it — the
actual item from the user's history that drove the collaborative score, the actual
brand they keep buying.

One deliberate correction. Popularity is usually the largest single contributor,
because popular items really are more likely to be bought — so the first version
returned "Trending in Skincare right now" for every card. Features are now tiered: a
personalised reason wins whenever its contribution is within 25% of the top
contributor's. The raw attributions are still returned in `evidence` and rendered as
bars in the UI, so nothing is hidden — the reordering changes emphasis, not facts.

Templates rather than an LLM: templates are grounded in the feature values and cannot
claim a reason the model did not use.

### Serving — `src/pipeline/service.py`, `src/api/`

`RecommendationService` loads artifacts once at startup and holds them in memory. No
request path touches training code or a database.

| Endpoint | Purpose |
|---|---|
| `POST /api/recommend` | main feed; strategy, k, and MMR λ are all parameters |
| `GET /api/items/{id}/similar` | product-page rail |
| `GET /api/onboarding` | category-spread popular items for the cold-start picker |
| `GET /api/users`, `/api/users/{id}/history` | demo affordances for evaluators |
| `GET /api/items/search` | title and brand substring search |
| `GET /api/metrics` | the evaluation table, so README numbers are checkable live |
| `GET /api/health` | readiness, catalogue size, whether the ranker loaded |

The evaluation harness benchmarks the **same** `RecommendationService` object the API
wraps, through a thin adapter. The code path evaluators exercise in the browser is the
one that produced the numbers in the README.

---

## Serving latency

| Stage | Typical |
|---|---|
| Retrieval (4 sources) | ~8 ms |
| Feature construction (500 candidates) | ~4 ms |
| LightGBM inference | ~3 ms |
| MMR + business rules | ~2 ms |
| Explanation generation | ~8 ms |
| **End to end** | **23–28 ms** |

Single-model strategies land under 1 ms since they skip stages two and three.
Measured on the sample dataset (1,797 items); retrieval and feature construction grow
with catalogue size, the rest does not.

---

## What production would need next

- **Session signals.** Add-to-cart, dwell, and search queries are stronger intent
  than a purchase from six months ago. A sequential model (SASRec, GRU4Rec) over
  session events is the highest-value addition.
- **A feedback loop.** Log impressions and clicks, then train the ranker on observed
  outcomes instead of held-out purchases. This is the difference between a model that
  predicts behaviour and one that shapes it.
- **Exploration.** A bandit layer over the final slate, so new and tail items get
  measured exposure rather than being permanently buried by cold-start features.
- **A real ANN index.** Exact cosine is fine at this scale; past ~100k items the
  content path needs FAISS or ScaNN.
- **Online evaluation.** Interleaving or A/B. Every offline number in this repo is a
  proxy.
