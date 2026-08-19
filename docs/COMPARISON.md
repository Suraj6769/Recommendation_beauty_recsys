# Benchmarked against Nykaa

The storefront takes its structure and visual language from Nykaa — India's dominant
beauty marketplace — because that is the closest real product to what this system
does. This is an honest accounting of where it lands.

---

## Similarities

**Two-stage retrieval and ranking.** Nykaa, like every marketplace at scale, cannot
score its full catalogue per request. The retrieve-then-rank shape here is the same
one their feed must use, for the same arithmetic reasons.

**Multi-source candidates.** Their homepage rails are visibly different generators —
"Trending now", "Because you viewed", "Recommended for you", "Bestsellers in
Skincare". Each is a retrieval source with its own logic, which is exactly the
structure of `src/pipeline/candidates.py`.

**Category and brand affinity as ranking signals.** Beauty shoppers are unusually
brand-loyal and unusually category-concentrated. Brand and sub-category affinity are
strong features here and clearly matter there.

**Similar-items rail on the product page.** Both use an item-item model rather than a
personalised one, because the anchor item is a stronger intent signal than the
shopper's history at that moment.

**Diversity constraints in the feed.** Nykaa does not show eight products from one
brand in a row. Neither does this, via the brand cap.

---

## Differences

| | Nykaa | This system |
|---|---|---|
| **Signals** | views, clicks, add-to-cart, wishlist, search, dwell, returns | purchases with a rating ≥ 4, only |
| **Freshness** | real-time session context | batch-trained, static artifacts |
| **Exploration** | bandits / controlled ramps for new SKUs | none; new items get buried |
| **Business layer** | inventory, margin, sponsored placements, delivery pincode | brand cap only |
| **Explanations** | rail titles ("Because you viewed X") | per-item, feature-attributed |
| **Evaluation** | continuous online A/B | offline leave-one-out only |
| **Scale** | millions of SKUs, tens of millions of users | 1.8k items, 2.5k users in the demo |

Two of these differences run in the other direction and are worth naming:

**Explanation depth.** Nykaa explains at the *rail* level — a whole shelf labelled
"Because you viewed X". This explains at the *item* level, with the actual feature
attributions the ranker used exposed in the UI. For a shopper that is a marginal
difference; for anyone debugging the model it is a large one.

**Model transparency.** The strategy switcher lets you run the same shopper through
six different models side by side. No production storefront exposes that, and it
should not — but as an evaluation surface it is more convincing than a results table.

---

## Current limitations

1. **No session layer.** The single biggest gap. A shopper browsing sunscreen right
   now is a far stronger signal than anything they bought in March, and this system
   cannot see it.
2. **No feedback loop.** The model never learns from what it recommended. It predicts
   behaviour; it does not shape and then measure it.
3. **Popularity bias in the ranker.** `pop_score` is the top feature by gain. Without
   propensity correction, the ranker is partly rewarded for predicting exposure
   rather than preference.
4. **Substitute/complement confusion.** Documented with live output in
   `docs/TEST_CASES.md`. The most visible quality defect in the feed.
5. **Shade-blind content model.** Beauty attributes that determine whether a product
   is *usable* are being handled as free text.
6. **EASE ceiling at ~30k items.** Needs sharding or replacement past that.
7. **No commercial constraints.** No stock, margin, delivery serviceability, or
   sponsored inventory — all of which shape a real marketplace feed.

---

## Areas for improvement, in priority order

1. **Typed beauty attributes.** Lift shade, undertone, finish, skin type, and hair
   type out of the text and into structured features with their own distance
   function. Highest quality gain per unit of work, and it fixes a defect that makes
   recommendations unusable rather than merely mediocre.
2. **Directional complement mining.** Learn what follows what from basket and
   sequence data, then add it as a ranking feature. Fixes the most visible defect.
3. **Propensity-corrected training labels.** Stop rewarding the ranker for
   predicting popularity.
4. **Impression logging.** Nothing else on this list can be validated without it.

---

## What I would build next with more time

**A session-based sequential model.** SASRec or GRU4Rec over the last N events,
added as a fifth retrieval source and a ranking feature. In beauty, intent shifts
fast — someone shopping for a wedding look this week is a different shopper from the
same person restocking cleanser next month. Batch models cannot see that at all.

**A bandit exploration slot.** Reserve one or two positions per feed for
under-exposed items chosen by Thompson sampling. This is the only way out of the
cold-item trap: an item that is never shown never accumulates the data that would let
the model learn it is good.

**An online evaluation harness.** Interleaving is the cheapest credible option —
blend two rankers' outputs into one feed and attribute clicks. Without it every
number in this repo remains a proxy, and I would rather say so than imply otherwise.

**A replenishment model as a separate product.** "Time to restock your cleanser" is a
different prediction from "you might like this serum", it has different success
criteria, and in beauty it is probably worth more revenue. Conflating the two, as
this system currently does, makes both worse.
