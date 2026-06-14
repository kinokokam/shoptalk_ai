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
        with st.form("add_product", clear_on_submit=True):
            a1, a2, a3, a4 = st.columns([3, 4, 1.6, 1.4])
            new_name = a1.text_input("Product name", placeholder="Cooling Gel Pillow")
            new_desc = a2.text_input("Short description",
                                     placeholder="memory-foam pillow with cooling gel")
            new_price = a3.number_input("Price S$", 1, 100_000, 30, step=1)
            a4.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
            submitted = a4.form_submit_button("➕ Add")
        if submitted and new_name and new_desc:
            cat, _ = classify_product(new_name, new_desc, CATEGORIES)
            ss["m2_added"].append({"name": new_name, "description": new_desc,
                                   "price": float(new_price), "category": cat})
            st.rerun()
        elif submitted:
            st.warning("Add a product name and description first.")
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
