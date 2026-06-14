# Module 2 v2 — "Find your first product to promote" design

**Date:** 2026-06-14
**Status:** Approved (brainstorm) → pending spec review
**Scope:** Reframe and extend Module 2 (`pages/2_Product_Creator_Fit_Matcher.py`, `modules/fit_matcher.py`).

## 1. Goal

Reframe Module 2 for **beginner creators who don't know where to start**: a friendly
"what do you want to sell today?" flow that takes a short profile, returns the top-5
products to promote, lets them pin & re-rank, lets them test their own product (with
auto category prediction), and explains the charts in plain language with export.

## 2. Reframe / landing

- Hero headline: **"What do you want to sell today?"** with beginner-oriented copy
  and a one-line "who it's for". Uses the existing `page_header` + navbar.

## 3. The profile form (two paths, one `st.form`)

A path toggle at the top:
- **🌱 I'm brand new** → free-text *"What are you into / what do you post about?"* (interests).
- **📦 I've promoted before** → *previous product category* (selectbox of the 7 categories).

Shared fields:
- **TikTok handle** — optional, **cosmetic only** (personalises copy; no live fetch — TikTok is blocked).
- **Followers** — number input.
- **Content type** — preset chips (Reviews · Hauls/Unboxing · Tutorials · Vlogs/Lifestyle · Comedy) + optional free text.

**Input → algorithm mapping (reuses the proven engine):**
- `niche_text` = composed string from interests/category + content type (+ handle is ignored by the model).
- `avg_video_views` = `followers × 0.10` (a stated, surfaced assumption; "advanced" expander lets the user override the views directly).
- Call existing `rank_products(products, niche_text, avg_video_views, top_k=...)` → MiniLM cosine (0.7) blended with commission upside (0.3). **No change to the scoring math.**

## 4. Top-5 results + pin & re-rank

- Render the top-5 as cards: name, category, price, est. monthly commission, fit score,
  and a plain **fit verdict** (`fit_verdict(score)` → "Strong fit" / "Decent fit" / "Weak fit").
- Each card has a **📌 pin** toggle; pinned product names live in `st.session_state["pinned"]`.
- **"Re-rank around my pins"** button: keep pinned products, fill the remaining slots
  with the next-best non-pinned products from the full ranking. Implemented by ranking
  the whole catalog (`top_k=len(products)`) and selecting `pinned + next-best until 5`.

## 5. Add-your-own-product tester (with zero-shot category prediction)

A separate panel below the top-5:
- Inputs: product **name** + **description**.
- **Zero-shot category prediction** into the **existing 7 categories** (no new dataset,
  no training): `classify_product(name, desc)` embeds the product text and a rich
  **prototype string per category** with MiniLM (already loaded), returns the
  nearest category by cosine + a confidence (0–1). The predicted category is shown
  with confidence and is **user-editable** (selectbox override).
- Using the (predicted or overridden) category, compute the product's **niche fit**
  = cosine similarity between its text (`name. category. description`) and the user's
  `niche_text` (`niche_fit(product_text, niche_text)`). Show: a plain **niche-fit
  verdict** and **where it would slot by niche fit** among the current top-5 (e.g.
  "stronger niche fit than 3 of your 5"). Earnings are **not** computed for an
  off-catalog product (we have no price/commission for it) — this is explicitly a
  *does-it-fit-my-niche* check, stated in the UI.
- Honesty: prediction is a heuristic zero-shot estimate, always overridable.

### Category prototypes
`CATEGORY_PROTOTYPES` maps each of the 7 catalog categories to a descriptive phrase, e.g.
- Beauty → "skincare, makeup, serums, cosmetics, lipstick, foundation, masks, sunscreen"
- Personal Care → "toothpaste, deodorant, shampoo, body wash, hygiene, grooming, shaving"
- Home Care → "cleaning supplies, detergent, dishwashing, disinfectant, laundry"
- Home & Living → "kitchenware, storage, decor, bedding, organisers, home gadgets"
- Food & Beverage → "snacks, drinks, coffee, tea, instant food, sauces, supplements"
- Sports & Lifestyle → "fitness gear, workout equipment, yoga, sportswear, outdoor, water bottles"
- Electronics Accessories → "phone cases, chargers, earbuds, cables, power banks, tech accessories"
(Exact category names are read from the catalog at runtime so they always match.)

## 6. Friendlier graphs + export

- Keep the fit-vs-earnings scatter, but add:
  - A plain **"How to read this"** sentence: *"Each dot is a product. Aim top-right —
    strong niche fit (x) AND higher monthly earnings (y)."*
  - Beginner-friendly axis titles and a subtle target annotation toward top-right.
- Add a **⬇ Download top-5 (CSV)** button (`st.download_button`) exporting the shown table.

## 7. Files / architecture

- **Modify `modules/fit_matcher.py`** (pure-Python core, unit-testable):
  - `CATEGORY_PROTOTYPES: dict[str, str]`.
  - `classify_product(name: str, description: str, categories: list[str]) -> tuple[str, float]`
    — zero-shot nearest-category via MiniLM, returns (category, confidence).
  - `fit_verdict(score: float) -> str` — verdict on a 0–1 value (≥0.66 Strong, ≥0.40 Decent,
    else Weak). Used for the top-5 (blended `fit_score`) and, after min-max normalising the
    tester's similarity against the top-5 similarities, for the tester verdict too.
  - `niche_fit(product_text: str, niche_text: str) -> float` — cosine similarity via the
    shared MiniLM embedder (used by the add-your-own tester).
  - `rank_products` already supports `top_k`; the page passes `top_k=len(products)` for re-rank.
- **Rewrite `pages/2_Product_Creator_Fit_Matcher.py`**: reframe, two-path form, pin/re-rank
  (session_state), add-product tester, friendlier viz + CSV export. Keep navbar + page_header.
- **`tests/test_fit_matcher.py`** (new): `fit_verdict` thresholds; `classify_product` sanity
  (e.g. "matte liquid lipstick" → Beauty; "stainless steel protein shaker bottle" →
  Sports & Lifestyle); pin/fill selection logic (pure helper).
- No new datasets, no new models (MiniLM reused), no taxonomy change.

## 8. Data flow

```
form inputs ─→ niche_text + avg_views(=0.10×followers) ─→ rank_products (MiniLM 0.7 + commission 0.3)
                                                              │
                                              top-5 cards ←──┘ (+ fit_verdict)
pins (session_state) ─→ re-rank: keep pinned + next-best non-pinned → new 5
add-your-own (name, desc) ─→ classify_product (MiniLM vs CATEGORY_PROTOTYPES) ─→ predicted category (editable)
                                                                                  │
                            niche_fit(product, niche) ─→ verdict + slots-by-fit ←─┘  (no earnings: off-catalog)
top-5 ─→ st.download_button (CSV)
```

## 9. Error handling

- Empty/short form → Generate disabled until minimum inputs present (path-appropriate).
- Add-your-own with empty name/description → tester disabled until both present.
- Re-rank with all 5 pinned → no-op (nothing to refill); with 0 pinned → regenerates fresh.
- MiniLM unavailable → same failure surface as today (model load error) — out of scope to change.

## 10. Testing

- pytest: `fit_verdict` thresholds; `classify_product` on obvious products (deterministic
  given the model); the pin/fill selection helper on a synthetic ranked list.
- Headless `AppTest` on `pages/2` loads without exception.
- Live preview: form (both paths), top-5 + pin/re-rank, add-your-own classification +
  fit, scatter "how to read", CSV download.

## 11. Out of scope (YAGNI)

- The Kaggle `lakritidis/product-classification-and-categorization` dataset and the
  20-label Amazon taxonomy — rejected: wrong taxonomy (app uses 7), and no trained
  classifier is needed (zero-shot covers it).
- Expanding the 7-category taxonomy.
- Any live TikTok fetch from the handle (blocked).
- Changing the 0.7/0.3 fit blend or the MiniLM model.
