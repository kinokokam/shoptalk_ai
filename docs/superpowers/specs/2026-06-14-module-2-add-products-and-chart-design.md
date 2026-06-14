# Module 2 improvements — add-your-own products on the chart + category filter

**Date:** 2026-06-14
**Status:** Approved (brainstorm) → pending spec review
**Scope:** Extend the existing Module 2 (`pages/2_Product_Creator_Fit_Matcher.py`,
`modules/fit_matcher.py`). Builds on the merged Module 2 v2 (beginner matcher).

## 1. Goal

Make Module 2's matching more transparent and its product tester more useful:
let creators **filter to a single category**, **add up to 5 of their own products**
(with auto-predicted category + price), and **see those products plotted on the
fit-vs-earnings chart in a distinct colour** so they can eyeball whether their
product lands in the strong "top-right" zone alongside the catalog top-5.

## 2. Same-category filter (answers "why do other categories appear?")

- A **"Show products from"** selectbox above/near the results: `All categories`
  (default) + the 7 catalog categories.
- When a specific category is chosen, the catalog is filtered to that category
  *before* ranking (`rank_products` runs on the subset).
- A one-line caption explains the behaviour: matching is by **meaning** (semantic
  similarity), not a hard category rule, so cross-category products can rank — use
  the filter to force strict single-category results.
- Works for both form paths (it filters the catalog pool; independent of the
  brand-new/promoted-before choice).

## 3. Add up to 5 of your own products

Replaces the single-product tester with a **multi-add** panel.

- Inputs: **name**, **description**, **price (S$)**. **➕ Add product** button,
  disabled when any field is empty or when 5 products are already added.
- On add: `classify_product(name, desc, categories)` predicts the category; append
  `{name, description, price, category}` to `st.session_state["m2_added"]` (cap 5).
- **Added list:** one row per added product showing name, an **editable category
  selectbox** (pre-filled to the prediction; keyed per row), price, estimated
  monthly earnings, a niche-fit verdict, and a **✕ Remove** button.
- Editing a row's category recomputes its earnings (category-typical commission)
  and its chart position.

## 4. Earnings for added products (category-typical commission)

- `category_commission(products)` returns a dict of **mean `commission_rate` per
  category** from the real catalog.
- For an added product: `est_monthly_earnings = price × category_commission[cat] ×
  (avg_views × ATTRIBUTION_RATE)`, where `avg_views` comes from the form
  (followers × 10% or the Advanced override). Same formula/units as catalog
  products, so points are directly comparable.
- Honesty: the commission is a **category-typical estimate**, stated in the UI.

## 5. The layered chart

A single fit-vs-earnings scatter built with `alt.layer`:
- **Base layer** — catalog top-5: category-coloured circles (current behaviour),
  x = niche fit (similarity), y = est. monthly earnings, tooltip name/category/fit/earnings.
- **Added layer** — the user's products: a **distinct gold ◆ diamond mark**
  (e.g. `#FFCC33`, `shape="diamond"`, filled, larger) plus **text labels** of the
  product name, plotted by their real similarity (x) and earnings (y).
- Up to **10 points** total. Caption: *"◆ = products you added — are they in the
  strong top-right zone (high fit AND high earnings)?"*
- x/y axes shared so both layers align.

## 6. Niche fit for added products

- `similarity = niche_fit(f"{name}. {category}. {description}", niche_text)`.
- Verdict: min-max normalise the added product's similarity against the combined
  set (catalog top-5 + all added) and pass to `fit_verdict` — consistent with the
  existing tester.

## 7. Files / architecture

- **Modify `modules/fit_matcher.py`** — add `category_commission(products:
  pd.DataFrame) -> dict[str, float]` (pure, catalog mean per category). Reuse
  existing `classify_product`, `niche_fit`, `fit_verdict`.
- **Modify `pages/2_Product_Creator_Fit_Matcher.py`** — add the category filter
  (pre-rank), the multi-add panel (session_state list, cap 5, per-row override +
  remove), and the layered chart (catalog + added). Keep pins/re-rank and CSV.
- **Modify `tests/test_fit_matcher.py`** — add a `category_commission` test.

## 8. Data flow

```
category filter ─→ pool = products[category==pick] (or all)
form ─→ niche_text, avg_views ─→ rank_products(pool, ...) ─→ top-5 (base chart layer)

add (name, desc, price) ─→ classify_product ─→ category (editable)
                           niche_fit ─→ similarity (x)
                           price × category_commission[cat] × avg_views×2% ─→ earnings (y)
                                                          └─→ added layer (gold ◆ + labels)
chart = layer(base_circles, added_diamonds, added_text)
```

## 9. Error handling

- ➕ Add disabled until name+description+price present and fewer than 5 added.
- Remove buttons drop a product from `m2_added` and the chart.
- If no products added yet, the chart shows only the catalog top-5 (no added layer).
- A new search (Generate) clears `m2_added`.
- Category filter that yields fewer than 5 products → show however many exist
  (rank_products `top_k` is clamped by available rows; pin/re-rank still works).

## 10. Testing

- pytest: `category_commission` returns a per-category mean within (0,1] and covers
  all catalog categories; existing `classify_product`/`fit_verdict`/`niche_fit`/
  `select_with_pins` tests stay green.
- Headless `AppTest` on `pages/2` loads without exception.
- Live preview: category filter narrows results; add 2–3 products (incl. an
  override) → they appear as gold diamonds on the chart with labels; remove works;
  earnings/verdict update on category override.

## 11. Out of scope (YAGNI)

- Persisting added products beyond the session.
- Asking for a custom commission per added product (category-typical is enough).
- Changing the catalog taxonomy or the 0.7/0.3 blend.
- Any live TikTok fetch.
