# Module 2 — Add-Your-Own Products on the Chart + Category Filter — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a same-category filter, let creators add up to 5 of their own priced products (auto-classified, category-typical commission), and plot those products as distinct gold diamonds on the fit-vs-earnings chart alongside the catalog top-5.

**Architecture:** One pure helper (`category_commission`) goes in `modules/fit_matcher.py` with a unit test; the rest is a rewrite of `pages/2_Product_Creator_Fit_Matcher.py` adding the filter (pre-rank), a multi-add panel (`st.session_state` list, cap 5, per-row override + remove), and a layered Altair chart (catalog circles + added diamonds + labels). Reuses existing `classify_product`/`niche_fit`/`fit_verdict`/`rank_products`/`select_with_pins`.

**Tech Stack:** Python, Streamlit 1.58, pandas, sentence-transformers (MiniLM), altair, pytest.

---

## File Structure

- `modules/fit_matcher.py` — add `category_commission(products) -> dict[str,float]` (pure).
- `pages/2_Product_Creator_Fit_Matcher.py` — full rewrite (category filter, multi-add, layered chart). Keeps pins/re-rank/CSV.
- `tests/test_fit_matcher.py` — add a `category_commission` test.

Use the venv: `.venv/bin/python`, `.venv/bin/pytest`. Branch: `feat/module-2-add-products-chart`.

---

### Task 1: `category_commission` helper (TDD)

**Files:** Modify `modules/fit_matcher.py`; Modify `tests/test_fit_matcher.py`

- [ ] **Step 1: Add the failing test**

Append to `tests/test_fit_matcher.py`:

```python
def test_category_commission_means():
    import pandas as pd
    from modules.fit_matcher import category_commission
    df = pd.DataFrame({"category": ["A", "A", "B"],
                       "commission_rate": [0.10, 0.20, 0.30]})
    cc = category_commission(df)
    assert cc["A"] == 0.15
    assert cc["B"] == 0.30
```

- [ ] **Step 2: Run it to verify it fails**

Run: `.venv/bin/pytest tests/test_fit_matcher.py::test_category_commission_means -v`
Expected: FAIL — `ImportError: cannot import name 'category_commission'`.

- [ ] **Step 3: Implement it**

Append to `modules/fit_matcher.py`:

```python
def category_commission(products: pd.DataFrame) -> dict[str, float]:
    """Category-typical commission = mean commission_rate per category in the catalog.
    Used to estimate earnings for user-added (off-catalog) products."""
    return products.groupby("category")["commission_rate"].mean().round(3).to_dict()
```

- [ ] **Step 4: Run the full test file**

Run: `.venv/bin/pytest tests/test_fit_matcher.py -v`
Expected: 8 passed.

- [ ] **Step 5: Commit**

```bash
git add modules/fit_matcher.py tests/test_fit_matcher.py
git commit -m "feat: category_commission helper (catalog mean per category)"
```

---

### Task 2: Rewrite the Module 2 page (filter + multi-add + layered chart)

**Files:** Modify (full rewrite): `pages/2_Product_Creator_Fit_Matcher.py`

- [ ] **Step 1: Replace the file contents**

Write `pages/2_Product_Creator_Fit_Matcher.py`:

```python
"""Module 2: Find your first product to promote (beginner creator matcher).

Tell us where you're starting from + your content → top-5 products to promote.
Filter by category, pin & re-rank, and add up to 5 of your own priced products
(auto-classified) to see where they land on the fit-vs-earnings chart.
"""

import altair as alt
import pandas as pd
import streamlit as st

from modules.fit_matcher import (ATTRIBUTION_RATE, COMMISSION_WEIGHT, SIM_WEIGHT,
                                 category_commission, classify_product, fit_verdict,
                                 niche_fit, rank_products, select_with_pins)
from modules.shared import inject_css, load_products, page_header, style_altair, top_nav

st.set_page_config(page_title="Find a product to promote", page_icon="🤝", layout="wide")
inject_css()
top_nav("matcher")
page_header(
    "What do you want to sell today?",
    "New to TikTok Shop and not sure what to promote? Tell us about you and your "
    "content — we'll match you to the 5 products worth your time, by niche fit and "
    "real earning potential.",
    icon="matcher",
)

products = load_products()
CATEGORIES = sorted(products["category"].unique().tolist())
CONTENT_PRESETS = ["Reviews", "Hauls / Unboxing", "Tutorials / How-to",
                   "Vlogs / Lifestyle", "Comedy / Skits"]
CAT_COMMISSION = category_commission(products)

ss = st.session_state
ss.setdefault("m2_ranked_ids", None)
ss.setdefault("m2_full", None)
ss.setdefault("m2_niche", "")
ss.setdefault("m2_avg_views", 1)
ss.setdefault("m2_rejected", [])
ss.setdefault("m2_added", [])

# ------------------------------------------------------------- profile inputs
path = st.radio("Where are you starting from?",
                ["🌱 I'm brand new", "📦 I've promoted before"], horizontal=True)

left, right = st.columns(2)
with left:
    if path.startswith("🌱"):
        niche_seed = st.text_input(
            "What are you into / what do you post about?",
            placeholder="e.g. budget home workouts for small HDB flats",
        )
    else:
        niche_seed = st.selectbox("What category have you promoted before?", CATEGORIES)
    content = st.multiselect("What content do you make?", CONTENT_PRESETS)
    content_other = st.text_input("Anything else about your content? (optional)",
                                  placeholder="e.g. honest reviews, no fluff")
with right:
    st.text_input("TikTok handle (optional)", placeholder="@yourhandle")  # cosmetic only
    followers = st.number_input("How many followers do you have?",
                                0, 100_000_000, 5_000, step=500)
    with st.expander("Advanced (optional)"):
        views_override = st.number_input(
            "Average views per video (0 = estimate from followers)",
            0, 50_000_000, 0, step=500)

cat_filter = st.selectbox("Show products from", ["All categories"] + CATEGORIES)
st.caption("Matches are by **meaning**, not a strict category rule — so a few nearby "
           "categories can appear (handy for cross-sell). Pick one category to force "
           "strict results.")

niche_bits = [b for b in [niche_seed] + content + [content_other] if b]
niche_text = ", ".join(niche_bits)
avg_views = views_override if views_override > 0 else max(1, int(followers * 0.10))

go = st.button("✨ Find my top 5 products", type="primary", disabled=not niche_text)
st.caption(f"We estimate ~{avg_views:,} views/video from your followers (×10%) — set it "
           "yourself under Advanced. Your handle only personalises copy; we don't pull "
           "live TikTok data.")

if go:
    pool = (products if cat_filter == "All categories"
            else products[products["category"] == cat_filter])
    with st.spinner("Embedding the catalog with MiniLM on CPU (first run downloads ~90 MB)…"):
        full = rank_products(pool, niche_text, avg_views, top_k=len(pool))
    ss["m2_ranked_ids"] = full["product_id"].tolist()
    ss["m2_full"] = full
    ss["m2_niche"] = niche_text
    ss["m2_avg_views"] = avg_views
    ss["m2_rejected"] = []
    ss["m2_added"] = []
    for key in [k for k in list(ss.keys()) if k.startswith("pin_")]:
        ss[key] = False

# ------------------------------------------------------------------- results
if ss["m2_ranked_ids"]:
    full = ss["m2_full"]
    pinned = [pid for pid in ss["m2_ranked_ids"] if ss.get(f"pin_{pid}")]
    shown_ids = select_with_pins(ss["m2_ranked_ids"], pinned, ss["m2_rejected"], 5)
    shown = (full[full["product_id"].isin(shown_ids)]
             .set_index("product_id").loc[shown_ids].reset_index())

    st.subheader("Your top 5 products to promote")
    st.caption("📌 Pin the ones you like, then **Re-rank around my pins** to swap the "
               "rest for fresh ideas.")

    hdr = st.columns([0.6, 4, 1.3, 1.8, 2.0])
    for col, title in zip(hdr, ["", "Product", "Price", "Est. $/mo", "Fit"]):
        if title:
            col.markdown(f"**{title}**")
    for _, r in shown.iterrows():
        c = st.columns([0.6, 4, 1.3, 1.8, 2.0])
        c[0].checkbox("pin", key=f"pin_{r['product_id']}", label_visibility="collapsed")
        c[1].markdown(
            f"**{r['name']}**  \n<span style='color:var(--muted)'>{r['category']}</span>",
            unsafe_allow_html=True)
        c[2].markdown(f"S${r['price_sgd']:.0f}")
        c[3].markdown(f"S${r['est_monthly_commission_sgd']:.0f}")
        c[4].markdown(f"**{r['fit_score']:.2f}** · {fit_verdict(r['fit_score'])}")

    if st.button("🔄 Re-rank around my pins"):
        cur_pinned = [pid for pid in shown_ids if ss.get(f"pin_{pid}")]
        ss["m2_rejected"] = ss["m2_rejected"] + [pid for pid in shown_ids if pid not in cur_pinned]
        st.rerun()

    # ---- add up to 5 of your own products
    st.divider()
    st.subheader("Add your own products")
    st.caption("Add up to 5 products you're considering — we auto-detect the category and "
               "plot them on the chart (gold ◆) so you can see if they land in the strong "
               "top-right zone. Commission is a category-typical estimate.")

    if len(ss["m2_added"]) < 5:
        a1, a2, a3, a4 = st.columns([3, 4, 1.6, 1.4])
        new_name = a1.text_input("Product name", key="add_name",
                                 placeholder="Cooling Gel Pillow")
        new_desc = a2.text_input("Short description", key="add_desc",
                                 placeholder="memory-foam pillow with cooling gel")
        new_price = a3.number_input("Price S$", 1, 100_000, 30, step=1, key="add_price")
        a4.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        if a4.button("➕ Add", disabled=not (new_name and new_desc)):
            cat, _ = classify_product(new_name, new_desc, CATEGORIES)
            ss["m2_added"].append({"name": new_name, "description": new_desc,
                                   "price": float(new_price), "category": cat})
            ss["add_name"] = ""
            ss["add_desc"] = ""
            st.rerun()
    else:
        st.caption("You've added 5 products (the max). Remove one to add another.")

    added_rows = []
    for i, item in enumerate(ss["m2_added"]):
        rc = st.columns([3, 2.4, 1.1, 2.6, 0.7])
        rc[0].markdown(f"**{item['name']}**")
        chosen = rc[1].selectbox("Category", CATEGORIES,
                                 index=CATEGORIES.index(item["category"]),
                                 key=f"add_cat_{i}", label_visibility="collapsed")
        ss["m2_added"][i]["category"] = chosen
        rc[2].markdown(f"S${item['price']:.0f}")
        earn = item["price"] * CAT_COMMISSION[chosen] * (ss["m2_avg_views"] * ATTRIBUTION_RATE)
        sim = niche_fit(f"{item['name']}. {chosen}. {item['description']}", ss["m2_niche"])
        rc[3].markdown(f"S${earn:.0f}/mo · fit {sim:.2f}")
        if rc[4].button("✕", key=f"add_rm_{i}"):
            ss["m2_added"].pop(i)
            st.rerun()
        added_rows.append({"name": item["name"], "category": chosen,
                           "similarity": sim, "est_monthly_commission_sgd": earn})

    # ---- layered fit-vs-earnings chart
    st.subheader("Fit vs earnings")
    st.caption("Each dot is a product. **Aim top-right**: strong niche fit (→) *and* higher "
               "monthly earnings (↑).  ◆ = products you added.")
    base = (
        alt.Chart(shown)
        .mark_circle(size=240, opacity=0.9, stroke="#25F4EE", strokeWidth=0.6)
        .encode(
            x=alt.X("similarity", title="Niche fit  →  better"),
            y=alt.Y("est_monthly_commission_sgd", title="Est. monthly earnings S$  ↑  better"),
            color=alt.Color("category", legend=None, scale=alt.Scale(scheme="tableau10")),
            tooltip=["name", "category", alt.Tooltip("similarity", format=".2f"),
                     alt.Tooltip("est_monthly_commission_sgd", format=",.0f")],
        )
    )
    layers = [base]
    if added_rows:
        added_df = pd.DataFrame(added_rows)
        diamonds = (
            alt.Chart(added_df)
            .mark_point(shape="diamond", filled=True, size=340,
                        color="#FFCC33", stroke="#6b5200", strokeWidth=0.8)
            .encode(x="similarity", y="est_monthly_commission_sgd",
                    tooltip=["name", "category", alt.Tooltip("similarity", format=".2f"),
                             alt.Tooltip("est_monthly_commission_sgd", format=",.0f")])
        )
        labels = (
            alt.Chart(added_df)
            .mark_text(dy=-15, color="#FFCC33", fontSize=11, fontWeight="bold")
            .encode(x="similarity", y="est_monthly_commission_sgd", text="name")
        )
        layers += [diamonds, labels]
    st.altair_chart(style_altair(alt.layer(*layers).properties(height=340)),
                    use_container_width=True)

    export = shown[["name", "category", "price_sgd", "commission_rate",
                    "similarity", "est_monthly_commission_sgd", "fit_score"]]
    st.download_button("⬇ Download these 5 (CSV)", export.to_csv(index=False),
                       file_name="my_top5_products.csv", mime="text/csv")
    st.caption(
        f"fit score = {SIM_WEIGHT:.0%} niche fit + {COMMISSION_WEIGHT:.0%} earning potential "
        f"(price × rate × {ATTRIBUTION_RATE:.0%} of avg views as monthly orders). Tunable."
    )
```

- [ ] **Step 2: Headless render check**

Run:
```bash
.venv/bin/python -c "from streamlit.testing.v1 import AppTest; at=AppTest.from_file('pages/2_Product_Creator_Fit_Matcher.py', default_timeout=600).run(); print('OK' if not at.exception else at.exception)" 2>/dev/null
```
Expected: `OK`.

- [ ] **Step 3: Exercise the generate path (catches runtime errors)**

Run:
```bash
.venv/bin/python - <<'PY' 2>/dev/null
from streamlit.testing.v1 import AppTest
at = AppTest.from_file('pages/2_Product_Creator_Fit_Matcher.py', default_timeout=600).run()
at.text_input[0].set_value("budget home gym workouts for small HDB flats").run()
at.button[0].click().run()
print("after generate:", "OK" if not at.exception else at.exception)
PY
```
Expected: `after generate: OK`. (If `text_input[0]`/`button[0]` indexing is off, inspect `at.text_input`/`at.button` and target the niche input + the "Find my top 5" button.)

- [ ] **Step 4: Commit**

```bash
git add pages/2_Product_Creator_Fit_Matcher.py
git commit -m "feat: Module 2 category filter + add up to 5 own products plotted on the chart"
```

---

### Task 3: Full verification (tests + live preview)

**Files:** none (verification only)

- [ ] **Step 1: Run the whole suite**

Run: `.venv/bin/pytest -q`
Expected: all pass (8 tests in `test_fit_matcher.py`).

- [ ] **Step 2: Headless load of app + page 2**

Run:
```bash
.venv/bin/python -c "
from streamlit.testing.v1 import AppTest
for p in ['app.py','pages/2_Product_Creator_Fit_Matcher.py']:
    at=AppTest.from_file(p, default_timeout=600).run()
    print(p, 'OK' if not at.exception else at.exception)
" 2>/dev/null
```
Expected: both `OK`.

- [ ] **Step 3: Live preview**

Start the server (`preview_start` / `streamlit run app.py`), open "Creator Match", and verify:
- "Show products from" = a single category → top-5 are all that category.
- Generate, then **Add your own products**: add 2–3 (e.g. "Cooling Gel Pillow" / "memory-foam pillow with cooling gel" / 49) → each appears with an auto-predicted category, editable dropdown, price, est earnings + fit.
- The chart shows the added products as **gold ◆ diamonds with name labels** alongside the catalog circles; positions look right (high-fit ones to the right).
- Override a category → its earnings/position update. Remove (✕) → it leaves the chart.
Fix any visual issues, re-verify.

- [ ] **Step 4: Final commit (only if preview fixes were needed)**

```bash
git add -A
git commit -m "fix: Module 2 add-products chart preview polish"
```

---

## Notes for the implementer

- Run everything through the venv. Branch `feat/module-2-add-products-chart`.
- **Do not** `git add README.md` — there's a stray, unrelated working-tree change to it; stage only the files each task lists.
- The chart is layered: catalog `shown` (circles, category colour) + `added_df` (gold diamonds + text). Both layers encode the SAME field names (`similarity`, `est_monthly_commission_sgd`) so the axes align; `style_altair` is applied to the combined `alt.layer(...)`.
- Added-product earnings reuse the catalog formula but with the **category-typical** commission (`CAT_COMMISSION[category]`), so off-catalog products (no real commission) are comparable.
- Clearing `ss["add_name"]/["add_desc"]` in the Add handler before `st.rerun()` resets the inputs (allowed because those widgets pass `key=` only, no `value=`).
- Keep the honesty captions (handle cosmetic, views estimate, commission category-typical).
