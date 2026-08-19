# Test cases

Every example below is real output from the running system, not an illustration.
Reproduce any of them by starting the API and calling the endpoint shown.

Automated coverage lives in `tests/test_recsys.py` — 40 tests across metrics, the
split, model contracts, the pipeline, and API error paths.

```bash
pytest -q     # 40 passed
```

---

## Successful scenarios

### 1. Cold start from onboarding picks

A brand-new visitor has no row in the training matrix. They pick three skincare
products and get a coherent feed immediately.

```
POST /api/recommend  {"seed_item_ids": [3 skincare items], "k": 8}

seeds:           Cleanser, Sunscreen, Face Mask
feed categories: Skincare ×8
latency:         30.2 ms
cold_start:      true
```

The content tower builds a profile from the seed items alone, so cold start flows
through the same pipeline as a full history — no special-cased code path. All eight
recommendations stayed in the category the shopper signalled.

### 2. The diversity control actually moves the feed

Same user, same k, only λ changes:

| λ | Distinct sub-categories | Distinct brands |
|---|---|---|
| 1.0 (pure relevance) | 3 | 8 |
| 0.5 | 6 | 10 |
| 0.1 (pure diversity) | **8** | **10** |

Sub-category spread nearly triples, doubling by the midpoint. This is the trade-off working as intended and is
visible live in the UI slider. `test_diversity_slider_changes_the_feed` guards against
the knob silently disconnecting.

### 3. Grounded, varied explanations

```
#1 Kama Ayurveda Niacinamide Foundation
   -> You have bought Foundation before
      + Matches the taste pattern in your recent picks
      + Shoppers who bought Kama Ayurveda Glycolic Acid Face Mask usually buy this next

#5 Plum Green Tea Hair Oil
   -> Shoppers who bought Colorbar Tea Tree Hair Oil usually buy this next
      + Trending in Haircare right now
      + You shop Haircare often
```

Each reason names the specific item, brand, or category that drove it, and the UI
renders the underlying feature attributions as bars.

### 4. The hybrid clearly beats every component

Recall@10 of 0.0933 against 0.0400 for the best single model — a 2.3× improvement
from combining sources and learning the blend, rather than picking a winner.

### 5. Sparse users still get personalised results

A user with only 4 interactions gets a hybrid feed that overlaps the pure-popularity
feed by just **1 of 5** items. Personalisation survives extreme sparsity rather than
collapsing to the bestseller list.

---

## Failure scenarios

These are the more useful half of this document.

### 1. Substitute vs complement confusion

**The failure.** The system cannot tell "similar to X" from "goes with X".

```
user U000000, dominant history sub-category: Body Lotion
feed sub-categories: Lipstick, Body Lotion, Lipstick, Lipstick, Body Lotion,
                     Lipstick, Lipstick, Moisturiser, Body Lotion, Body Lotion
repeat rate of dominant sub-category: 4/10
```

Four of ten slots go back to the category the shopper already buys from, and five
more are lipstick. Someone who just bought a body lotion rarely wants four more body
lotions — they might want a body wash, a hand cream, nothing at all.

**Why.** Co-occurrence is symmetric. If body lotion A and body lotion B are both
bought by body lotion buyers, the model sees them as interchangeable. Nothing in the feature set
encodes *sequence* or *purchase intent*.

**Fix.** Mine directional complement pairs from order-level baskets (what was bought
*in the same cart*, and what followed within N days), then add a
`is_complement_of_history` feature. Longer term this is what a sequential model
solves properly.

### 2. Shade blindness in the content tower

**The failure.** Text embeddings cannot see a shade.

```
anchor: Nykaa Cosmetics Peptides Blush - 310 Warm Sand

  sim=0.912  Nykaa Cosmetics Niacinamide Blush - 310 Warm Sand
  sim=0.874  Nykaa Cosmetics Shea Butter Blush  - 310 Warm Sand
  sim=0.736  Nykaa Cosmetics Vitamin C Lipstick - 310 Warm Sand   <-- a lipstick
  sim=0.708  Nykaa Cosmetics Shea Butter Lipstick - 310 Warm Sand <-- a lipstick
```

Two problems in one output. A completely different formulation in the same shade
scores 0.912 — effectively identical — because the strings differ by one token. Worse,
**two lipsticks rank above every other blush in the catalogue**, purely because they
share the shade code and the brand. Brand tokens are weighted ×3 in `build_item_text`
and, combined with the shade string, they swamp the product type entirely.

**Why.** Shade codes are a tiny fraction of the token string, and TF-IDF has no
concept of which tokens are semantically load-bearing. Dense embeddings would help
marginally, not fundamentally — this is a structured-attribute problem wearing text
clothing.

**Fix.** Pull shade, undertone, and finish out of the text and into typed categorical
features with their own distance function. Never treat a beauty attribute that
determines whether a product is *usable* as free text.

### 3. Popularity dominates the ranker

`pop_score` is the single largest feature by gain (0.20), with `item_pop_log` and
`pop_rank` also in the top five. The ranker learned that popular items are more
likely to be bought — true, and not what personalisation is for.

**Mitigation shipped.** The explanation layer promotes personalised reasons over
popularity ones when they are within 25% of the top contributor, so the surface is
not "trending right now" on every card.

**Honest limitation.** That fixes the explanation, not the ranking. Properly
correcting it needs inverse-propensity weighting on the training labels, so the
ranker stops being rewarded for predicting exposure instead of preference.

### 4. Brand-cap backfill can be defeated

`apply_business_rules` backfills when the cap would leave a short feed, on the
principle that a full page beats a strict rule. `test_business_rules_backfill_rather_
than_return_a_short_feed` pins this: with a single-brand candidate list and
`max_per_brand=1`, all four slots still come from that brand.

The trade-off is deliberate and the test documents it, but in production the right
answer is to widen retrieval rather than break the rule.

### 5. Cold *item* start is only half solved

The content path can retrieve a brand-new SKU, but every popularity feature for it is
zero, so the ranker pushes it down. A new product is reachable in principle and
invisible in practice.

**Fix.** An exploration slot — reserve one or two positions in each feed for a
bandit-selected under-exposed item, and treat the resulting impressions as the data
that lets the model learn about it.

### 6. Offline metrics cannot see counterfactuals

Every number in `docs/EVALUATION.md` measures whether the model reproduces what a
user actually did next. It cannot measure whether a *different* recommendation would
have performed better — the user never saw it. Only interleaving or an A/B test
answers that, and nothing in this repo substitutes for one.

### 7. Repeat and replenishment purchases inflate everything

Beauty has heavy replenishment: the same cleanser every eight weeks. When the
held-out item is a restock, any model that recommends recent history wins for the
wrong reason. This inflates all models roughly equally, so the *ranking between*
models stays informative while the absolute numbers are optimistic. A replenishment
detector would separate "recommend a repeat" from "recommend something new" as two
different products with two different evaluations.
