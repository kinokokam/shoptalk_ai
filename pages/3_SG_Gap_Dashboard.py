"""Module 3: SG Content-Commerce Gap Dashboard.

DistilBERT sentiment over mock SG TikTok Shop reviews x per-capita hashtag
supply vs ID/TH -> a ranked category opportunity score. A view selector keeps
one dashboard on screen at a time so the story stays legible for stakeholders.
"""

import altair as alt
import streamlit as st

from modules.gap_dashboard import category_opportunity, score_review_sentiment
from modules.shared import (business_callout, inject_css, load_channel_revenue,
                            load_hashtags, load_reviews, page_header, style_altair, top_nav)

st.set_page_config(page_title="SG Gap Dashboard", page_icon="📊", layout="wide")
inject_css()
top_nav("dashboard")
page_header(
    "SG Content-Commerce Gap Dashboard",
    "Where is SG demand not being met by content? Demand = DistilBERT sentiment over SG "
    "shop reviews; supply = per-capita shoppable-video volume vs ID/TH. Their product is "
    "the opportunity score.",
    icon="dashboard",
)

reviews = load_reviews()
hashtags = load_hashtags()

with st.spinner("Scoring review sentiment with DistilBERT on CPU (first run downloads ~270 MB)…"):
    scored = score_review_sentiment(reviews)
opp = category_opportunity(scored, hashtags)

# ------------------------------------------------------------- headline KPIs
top_cat = opp.iloc[0]
k1, k2, k3 = st.columns(3)
k1.metric("Biggest opportunity", top_cat["category"], f"score {top_cat['opportunity_score']}")
k2.metric("Its positive sentiment", f"{top_cat['positive_share']:.0%}", "demand is healthy")
k3.metric("Its content supply gap vs ID/TH", f"{top_cat['supply_gap']:.0%}",
          "supply is missing", delta_color="inverse")

# ------------------------------------------------------------- view selector
st.markdown('<div class="sect-label">Choose a view</div>', unsafe_allow_html=True)
VIEWS = ["Opportunity ranking", "Content supply vs ID/TH",
         "Demand health", "Real channel benchmark"]
view = st.segmented_control("Dashboard view", VIEWS, default=VIEWS[0],
                            label_visibility="collapsed")
view = view or VIEWS[0]

# ------------------------------------------------------ 1. opportunity ranking
if view == "Opportunity ranking":
    st.subheader("Category opportunity ranking")
    bar = (
        alt.Chart(opp)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X("opportunity_score", title="Opportunity score (demand × supply gap)"),
            y=alt.Y("category", sort="-x", title=None),
            color=alt.condition(alt.datum.category == top_cat["category"],
                                alt.value("#FE2C55"), alt.value("#25F4EE")),
            tooltip=["category", "opportunity_score",
                     alt.Tooltip("positive_share", format=".0%"),
                     alt.Tooltip("supply_gap", format=".0%"), "reviews"],
        )
        .properties(height=340)
    )
    st.altair_chart(style_altair(bar), use_container_width=True)
    st.caption(
        "opportunity = normalised(demand) × supply_gap, where demand = review volume × "
        "positive share, and supply_gap = 1 − SG per-capita videos ÷ mean(ID, TH). "
        "Red = the #1 target: healthy demand, thinnest content — the cheapest GMV to unlock."
    )

# ------------------------------------------------- 2. content supply vs ID/TH
elif view == "Content supply vs ID/TH":
    st.subheader("Per-capita content supply — SG vs ID / TH (videos / mo / M pop)")
    supply = opp.melt(
        id_vars="category",
        value_vars=["sg_per_capita", "id_per_capita", "th_per_capita"],
        var_name="market", value_name="per_capita",
    )
    supply["market"] = supply["market"].str[:2].str.upper()
    grouped = (
        alt.Chart(supply)
        .mark_bar(cornerRadiusEnd=3)
        .encode(
            x=alt.X("market", title=None, sort=["SG", "ID", "TH"]),
            y=alt.Y("per_capita", title="videos / mo / M pop"),
            color=alt.Color("market", legend=alt.Legend(title=None),
                            scale=alt.Scale(domain=["SG", "ID", "TH"],
                                            range=["#FE2C55", "#25F4EE", "#8590a8"])),
            column=alt.Column("category", header=alt.Header(labelAngle=-30, labelAlign="right"),
                              title=None),
            tooltip=["category", "market", alt.Tooltip("per_capita", format=",.0f")],
        )
        .properties(height=260, width=72)
    )
    st.altair_chart(style_altair(grouped))
    st.caption(
        "SG (red) sits far below the ID/TH benchmark in nearly every category — that "
        "shortfall is the content-supply gap that starves the conversion flywheel."
    )

# ---------------------------------------------------------- 3. demand health
elif view == "Demand health":
    st.subheader("Demand health by category (DistilBERT positive share)")
    sent = (
        alt.Chart(opp)
        .mark_bar(cornerRadiusEnd=4, color="#25F4EE")
        .encode(
            x=alt.X("positive_share", title="Positive review share", axis=alt.Axis(format=".0%")),
            y=alt.Y("category", sort="-x", title=None),
            tooltip=["category", alt.Tooltip("positive_share", format=".0%"), "reviews"],
        )
        .properties(height=340)
    )
    st.altair_chart(style_altair(sent), use_container_width=True)
    st.caption("Demand is broadly healthy — the bottleneck is supply, not desire.")
    with st.expander("Scored reviews (DistilBERT output)"):
        st.dataframe(
            scored[["category", "review_text", "stars", "sentiment", "sentiment_score"]],
            use_container_width=True, hide_index=True,
        )

# ----------------------------------------------- 4. real transaction benchmark
elif view == "Real channel benchmark":
    st.subheader("Real channel benchmark — TikTok Shop penetration")
    st.markdown(
        "A reality check from **160k real transactions** (2016–2022, Kaggle *E-Commerce & "
        "Retail Supply Chain*, pulled via the Kaggle MCP), where TikTok Shop is one channel "
        "among Amazon / Zalora / retail. It confirms TikTok Shop is a real but "
        "**under-penetrated** channel — #2 behind Amazon, with headroom in every category."
    )

    channel = load_channel_revenue()
    overall = channel.groupby("channel", as_index=False)["net_revenue"].sum()
    overall["is_tiktok"] = overall["channel"] == "TikTokShop"
    tiktok_share_total = (
        overall.loc[overall["is_tiktok"], "net_revenue"].sum() / overall["net_revenue"].sum()
    )

    cc1, cc2 = st.columns(2)
    with cc1:
        st.caption(f"Net revenue by channel — TikTok Shop = {tiktok_share_total:.0%} of total")
        mix = (
            alt.Chart(overall)
            .mark_bar(cornerRadiusEnd=4)
            .encode(
                x=alt.X("net_revenue", title="Net revenue 2016–2022 (S$)"),
                y=alt.Y("channel", sort="-x", title=None),
                color=alt.condition(alt.datum.is_tiktok,
                                    alt.value("#FE2C55"), alt.value("#4b5165")),
                tooltip=["channel", alt.Tooltip("net_revenue", format=",.0f")],
            )
            .properties(height=240)
        )
        st.altair_chart(style_altair(mix), use_container_width=True)
    with cc2:
        st.caption("TikTok Shop share of category revenue")
        piv = channel.pivot_table(index="category", columns="channel",
                                  values="net_revenue", aggfunc="sum", fill_value=0)
        share = (piv["TikTokShop"] / piv.sum(axis=1)).reset_index(name="tiktok_share")
        share_chart = (
            alt.Chart(share)
            .mark_bar(cornerRadiusEnd=4, color="#FE2C55")
            .encode(
                x=alt.X("tiktok_share", title="TikTok Shop % of category revenue",
                        axis=alt.Axis(format=".0%")),
                y=alt.Y("category", sort="-x", title=None),
                tooltip=["category", alt.Tooltip("tiktok_share", format=".1%")],
            )
            .properties(height=240)
        )
        st.altair_chart(style_altair(share_chart), use_container_width=True)

    st.caption(
        "Real but **global multi-channel** data — no SG/ID/TH split, so it corroborates the "
        "*channel* under-penetration story without replacing the SG content-gap thesis. "
        "Source: rajhkumarr/e-commerce-and-retail-supply-chain."
    )

business_callout(
    "Turns 'SG underperforms' into a ranked action list",
    f"Today the top target is <b>{top_cat['category']}</b> — {top_cat['positive_share']:.0%} "
    f"positive demand against a {top_cat['supply_gap']:.0%} content gap. Pointing Modules 1–2 "
    f"there concentrates scarce SG creator supply where each new video unlocks the most GMV.",
)
