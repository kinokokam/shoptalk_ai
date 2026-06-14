# Module 2 v2 — Beginner Product Matcher Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reframe Module 2 as a beginner-friendly "what do you want to sell today?" flow with a two-path profile form, top-5 matches with pin & re-rank, an add-your-own-product tester that auto-predicts category (zero-shot into the existing 7 categories), and friendlier charts with CSV export.

**Architecture:** Pure helpers go in `modules/fit_matcher.py` (verdict, zero-shot classify, niche-fit cosine, pin-selection) with pytest coverage; the MiniLM embedder already loaded by the module is reused — no new model or dataset. `pages/2_Product_Creator_Fit_Matcher.py` is rewritten to drive the new UX with `st.session_state` for pins/re-rank.

**Tech Stack:** Python, Streamlit 1.58, pandas, numpy, sentence-transformers (all-MiniLM-L6-v2), altair, pytest.

---

## File Structure

- `requirements.txt` — add `pytest` (not present on this branch's base).
- `modules/fit_matcher.py` — add `CATEGORY_PROTOTYPES`, `fit_verdict`, `niche_fit`, `classify_product`, `select_with_pins`; allow `rank_products(top_k=...)` full ranking (already supported).
- `pages/2_Product_Creator_Fit_Matcher.py` — full rewrite (reframe, two-path form, pin/re-rank, tester, friendlier viz + export).
- `tests/__init__.py`, `tests/test_fit_matcher.py` — new.

Use the venv for everything: `.venv/bin/python`, `.venv/bin/pytest`.

---

### Task 0: Add pytest dev dependency

**Files:** Modify `requirements.txt`; Create `tests/__init__.py`

- [ ] **Step 1: Add pytest**

Append to `requirements.txt`:

```
pytest>=8.0
```

- [ ] **Step 2: Create the tests package marker**

Create empty file `tests/__init__.py` (so `from modules import ...` resolves under pytest).

- [ ] **Step 3: Install + verify**

Run: `.venv/bin/pip install "pytest>=8.0" && .venv/bin/pytest --version`
Expected: prints a pytest version (e.g. `pytest 9.x`).

- [ ] **Step 4: Commit**

```bash
git add requirements.txt tests/__init__.py
git commit -m "build: add pytest dev dependency"
```

---

### Task 1: fit_matcher helpers (TDD)

**Files:**
- Modify: `modules/fit_matcher.py`
- Test: `tests/test_fit_matcher.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_fit_matcher.py`:

```python
from modules.fit_matcher import (CATEGORY_PROTOTYPES, classify_product, fit_verdict,
                                  niche_fit, select_with_pins)

CATEGORIES = ["Beauty", "Personal Care", "Home Care", "Home & Living",
              "Food & Beverage", "Sports & Lifestyle", "Electronics Accessories"]


def test_fit_verdict_thresholds():
    assert fit_verdict(0.90) == "Strong fit"
    assert fit_verdict(0.66) == "Strong fit"
    assert fit_verdict(0.50) == "Decent fit"
    assert fit_verdict(0.40) == "Decent fit"
    assert fit_verdict(0.20) == "Weak fit"


def test_select_with_pins_keeps_pins_and_fills():
    ranked = ["A", "B", "C", "D", "E", "F", "G", "H"]
    # pin B, nothing rejected -> B first, then best non-pinned
    assert select_with_pins(ranked, ["B"], [], 5) == ["B", "A", "C", "D", "E"]


def test_select_with_pins_skips_rejected():
    ranked = ["A", "B", "C", "D", "E", "F", "G", "H"]
    # pin B, reject A,C,D,E (cycled past) -> B + next best F,G,H
    assert select_with_pins(ranked, ["B"], ["A", "C", "D", "E"], 5) == ["B", "F", "G", "H"]


def test_select_with_pins_no_pins():
    ranked = ["A", "B", "C", "D", "E", "F"]
    assert select_with_pins(ranked, [], [], 3) == ["A", "B", "C"]


def test_classify_product_obvious_cases():
    cat, conf = classify_product("Matte Liquid Lipstick",
                                 "long-wear waterproof lip colour", CATEGORIES)
    assert cat == "Beauty"
    assert 0.0 <= conf <= 1.0
    cat2, _ = classify_product("Stainless Steel Protein Shaker Bottle",
                               "leakproof gym shaker for protein shakes", CATEGORIES)
    assert cat2 == "Sports & Lifestyle"


def test_niche_fit_orders_by_relevance():
    niche = "home gym workouts for small apartments, no equipment"
    related = niche_fit("Resistance Bands Set. Sports & Lifestyle. home workout bands", niche)
    unrelated = niche_fit("Matte Lipstick. Beauty. waterproof lip colour", niche)
    assert related > unrelated


def test_prototypes_cover_categories():
    for c in CATEGORIES:
        assert c in CATEGORY_PROTOTYPES
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/pytest tests/test_fit_matcher.py -v`
Expected: FAIL — `ImportError: cannot import name 'fit_verdict'` (etc.).

- [ ] **Step 3: Implement the helpers**

Append to `modules/fit_matcher.py`:

```python
# 7-category zero-shot prototypes (reuses the MiniLM embedder; no new model/dataset).
# Category KEYS must match the catalog's categories.
CATEGORY_PROTOTYPES = {
    "Beauty": "skincare, makeup, serums, cosmetics, lipstick, foundation, face masks, sunscreen",
    "Personal Care": "toothpaste, deodorant, shampoo, body wash, hygiene, grooming, shaving, oral care",
    "Home Care": "cleaning supplies, detergent, dishwashing liquid, disinfectant, laundry, household cleaners",
    "Home & Living": "kitchenware, storage, home decor, bedding, organisers, furniture, home gadgets",
    "Food & Beverage": "snacks, drinks, coffee, tea, instant food, sauces, supplements, groceries",
    "Sports & Lifestyle": "fitness gear, workout equipment, yoga, sportswear, outdoor, water bottles, athleisure",
    "Electronics Accessories": "phone cases, chargers, earbuds, cables, power banks, tech gadgets, accessories",
}


def fit_verdict(score: float) -> str:
    """Plain-language verdict for a 0-1 fit value."""
    if score >= 0.66:
        return "Strong fit"
    if score >= 0.40:
        return "Decent fit"
    return "Weak fit"


def niche_fit(product_text: str, niche_text: str) -> float:
    """Cosine similarity between a product text and a creator's niche (MiniLM)."""
    emb = _load_embedder()
    vecs = emb.encode([product_text, niche_text], normalize_embeddings=True)
    return float(vecs[0] @ vecs[1])


def classify_product(name: str, description: str,
                     categories: list[str]) -> tuple[str, float]:
    """Zero-shot category prediction into the given categories via MiniLM cosine
    against per-category prototype strings. Returns (category, confidence 0-1)."""
    emb = _load_embedder()
    protos = [f"{c}. {CATEGORY_PROTOTYPES.get(c, c)}" for c in categories]
    proto_emb = emb.encode(protos, normalize_embeddings=True)
    prod_emb = emb.encode([f"{name}. {description}"], normalize_embeddings=True)[0]
    sims = proto_emb @ prod_emb
    idx = int(np.argmax(sims))
    exp = np.exp((sims - sims.max()) * 10)        # temperature sharpens confidence
    conf = float(exp[idx] / exp.sum())
    return categories[idx], round(conf, 2)


def select_with_pins(ranked_names: list[str], pinned: list[str],
                     rejected: list[str], k: int) -> list[str]:
    """Keep pinned products (in ranked order), then fill remaining slots with the
    best non-pinned, non-rejected products, up to k."""
    pin_set, rej_set = set(pinned), set(rejected)
    pins = [n for n in ranked_names if n in pin_set]
    rest = [n for n in ranked_names if n not in pin_set and n not in rej_set]
    return (pins + rest)[:k]
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/pytest tests/test_fit_matcher.py -v`
Expected: 7 passed (the two model-loading tests take a few seconds).

- [ ] **Step 5: Commit**

```bash
git add modules/fit_matcher.py tests/test_fit_matcher.py
git commit -m "feat: fit verdict, zero-shot category classify, niche-fit, pin selection"
```

---

### Task 2: Rewrite the Module 2 page

**Files:** Modify (full rewrite): `pages/2_Product_Creator_Fit_Matcher.py`

- [ ] **Step 1: Replace the file contents**

Write `pages/2_Product_Creator_Fit_Matcher.py`:

```python
"""Module 2: Find your first product to promote (beginner creator matcher).

Tell us where you're starting from + your content → top-5 products to promote
(niche fit blended with commission upside). Pin the ones you like and re-rank
around them, test your own product (with auto category prediction), read the
chart in plain English, and export.
"""

import altair as alt
import streamlit as st

from modules.fit_matcher import (ATTRIBUTION_RATE, COMMISSION_WEIGHT, SIM_WEIGHT,
                                 classify_product, fit_verdict, niche_fit,
                                 rank_products, select_with_pins)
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

ss = st.session_state
ss.setdefault("m2_ranked_names", None)
ss.setdefault("m2_full", None)
ss.setdefault("m2_niche", "")
ss.setdefault("m2_rejected", [])
ss.setdefault("m2_tested", None)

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

niche_bits = [b for b in [niche_seed] + content + [content_other] if b]
niche_text = ", ".join(niche_bits)
avg_views = views_override if views_override > 0 else max(1, int(followers * 0.10))

go = st.button("✨ Find my top 5 products", type="primary", disabled=not niche_text)
st.caption(f"We estimate ~{avg_views:,} views/video from your followers (×10%) — set it "
           "yourself under Advanced. Your handle only personalises copy; we don't pull "
           "live TikTok data.")

if go:
    with st.spinner("Embedding the catalog with MiniLM on CPU (first run downloads ~90 MB)…"):
        full = rank_products(products, niche_text, avg_views, top_k=len(products))
    ss["m2_ranked_names"] = full["name"].tolist()
    ss["m2_full"] = full
    ss["m2_niche"] = niche_text
    ss["m2_rejected"] = []
    ss["m2_tested"] = None
    for key in [k for k in list(ss.keys()) if k.startswith("pin_")]:
        ss[key] = False

# ------------------------------------------------------------------- results
if ss["m2_ranked_names"]:
    full = ss["m2_full"]
    pinned = [n for n in ss["m2_ranked_names"] if ss.get(f"pin_{n}")]
    shown_names = select_with_pins(ss["m2_ranked_names"], pinned, ss["m2_rejected"], 5)
    shown = (full[full["name"].isin(shown_names)]
             .set_index("name").loc[shown_names].reset_index())

    st.subheader("Your top 5 products to promote")
    st.caption("📌 Pin the ones you like, then **Re-rank around my pins** to swap the "
               "rest for fresh ideas.")

    hdr = st.columns([0.6, 4, 1.3, 1.8, 2.0])
    for col, title in zip(hdr, ["", "Product", "Price", "Est. $/mo", "Fit"]):
        if title:
            col.markdown(f"**{title}**")
    for _, r in shown.iterrows():
        c = st.columns([0.6, 4, 1.3, 1.8, 2.0])
        c[0].checkbox("pin", key=f"pin_{r['name']}", label_visibility="collapsed")
        c[1].markdown(
            f"**{r['name']}**  \n<span style='color:var(--muted)'>{r['category']}</span>",
            unsafe_allow_html=True)
        c[2].markdown(f"S${r['price_sgd']:.0f}")
        c[3].markdown(f"S${r['est_monthly_commission_sgd']:.0f}")
        c[4].markdown(f"**{r['fit_score']:.2f}** · {fit_verdict(r['fit_score'])}")

    if st.button("🔄 Re-rank around my pins"):
        cur_pinned = [n for n in shown_names if ss.get(f"pin_{n}")]
        ss["m2_rejected"] = ss["m2_rejected"] + [n for n in shown_names if n not in cur_pinned]
        st.rerun()

    # ---- friendlier chart + export
    st.subheader("Fit vs earnings")
    st.caption("Each dot is one of your matches. **Aim top-right**: strong niche fit (→) "
               "*and* higher monthly earnings (↑).")
    chart = (
        alt.Chart(shown)
        .mark_circle(size=240, opacity=0.9, stroke="#25F4EE", strokeWidth=0.6)
        .encode(
            x=alt.X("similarity", title="Niche fit  →  better"),
            y=alt.Y("est_monthly_commission_sgd", title="Est. monthly earnings S$  ↑  better"),
            color=alt.Color("category", legend=None, scale=alt.Scale(scheme="tableau10")),
            tooltip=["name", "category", alt.Tooltip("similarity", format=".2f"),
                     alt.Tooltip("est_monthly_commission_sgd", format=",.0f")],
        )
        .properties(height=320)
    )
    st.altair_chart(style_altair(chart), use_container_width=True)

    export = shown[["name", "category", "price_sgd", "commission_rate",
                    "similarity", "est_monthly_commission_sgd", "fit_score"]]
    st.download_button("⬇ Download these 5 (CSV)", export.to_csv(index=False),
                       file_name="my_top5_products.csv", mime="text/csv")
    st.caption(
        f"fit score = {SIM_WEIGHT:.0%} niche fit + {COMMISSION_WEIGHT:.0%} earning potential "
        f"(price × rate × {ATTRIBUTION_RATE:.0%} of avg views as monthly orders). Tunable."
    )

    # ---- add-your-own-product tester
    st.divider()
    st.subheader("Got a product in mind? Test it")
    st.caption("Add any product — we'll auto-detect its category and check how well it fits "
               "your niche. (Earnings need a catalog price, so this is a niche-fit check.)")
    tc1, tc2 = st.columns(2)
    own_name = tc1.text_input("Product name", key="own_name",
                              placeholder="e.g. Cooling Gel Pillow")
    own_desc = tc2.text_input("Short description", key="own_desc",
                              placeholder="memory-foam pillow with cooling gel for hot nights")
    if st.button("Check this product", disabled=not (own_name and own_desc)):
        cat, conf = classify_product(own_name, own_desc, CATEGORIES)
        ss["m2_tested"] = {"name": own_name, "desc": own_desc, "cat": cat, "conf": conf}

    if ss["m2_tested"]:
        t = ss["m2_tested"]
        st.markdown(f"**{t['name']}** → predicted **{t['cat']}** "
                    f"(confidence {t['conf']:.0%})")
        chosen = st.selectbox("Override the category if needed:", CATEGORIES,
                              index=CATEGORIES.index(t["cat"]), key="own_cat")
        sim = niche_fit(f"{t['name']}. {chosen}. {t['desc']}", ss["m2_niche"])
        sims = shown["similarity"].tolist() + [sim]
        lo, hi = min(sims), max(sims)
        norm = (sim - lo) / (hi - lo) if hi > lo else 0.5
        beat = int((shown["similarity"] < sim).sum())
        st.markdown(f"**Niche fit:** {fit_verdict(norm)} — stronger niche fit than "
                    f"**{beat} of your {len(shown)}** current picks.")
```

- [ ] **Step 2: Verify the page loads headless**

Run:
```bash
.venv/bin/python -c "from streamlit.testing.v1 import AppTest; at=AppTest.from_file('pages/2_Product_Creator_Fit_Matcher.py', default_timeout=600).run(); print('OK' if not at.exception else at.exception)" 2>/dev/null
```
Expected: `OK` (no button pressed → no model load; just renders the form).

- [ ] **Step 3: Commit**

```bash
git add pages/2_Product_Creator_Fit_Matcher.py
git commit -m "feat: reframe Module 2 as beginner matcher with pin/re-rank, product tester, CSV export"
```

---

### Task 3: Full verification (tests + live preview)

**Files:** none (verification only)

- [ ] **Step 1: Run the whole suite**

Run: `.venv/bin/pytest -q`
Expected: all pass (Task 1's 7 tests).

- [ ] **Step 2: Headless load**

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
- Both paths show the right field (brand-new text vs promoted-before selectbox).
- Generate → top-5 with fit verdicts; pin two + Re-rank swaps the unpinned for fresh products.
- Scatter shows the "aim top-right" guidance; CSV download works.
- Add-your-own → e.g. "Matte Lipstick" predicts **Beauty**; override works; niche-fit verdict shows.
Fix any visual issues, re-verify.

- [ ] **Step 4: Final commit (only if preview fixes were needed)**

```bash
git add -A
git commit -m "fix: Module 2 beginner matcher preview polish"
```

---

## Notes for the implementer

- Run everything through the venv (`.venv/bin/...`).
- The path radio is intentionally OUTSIDE any `st.form` so switching paths re-renders the right field.
- `classify_product`/`niche_fit` call MiniLM (already `@st.cache_resource`); the tester re-runs `niche_fit` on each rerun — fine for two short strings.
- Pins persist in widget state (`pin_<name>` keys); `m2_rejected` accumulates cycled-past products so Re-rank brings in genuinely new ideas.
- No new datasets/models; keep the honesty notes (handle cosmetic, views estimated, classification is heuristic + overridable).
