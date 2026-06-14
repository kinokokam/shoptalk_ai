"""Module 2 core logic: Product–Creator Fit Matcher.

Embeds the catalog and a creator's niche with all-MiniLM-L6-v2 (CPU), then
ranks products by a blend of semantic fit and commission upside:

    fit_score = 0.7 * cosine_similarity_norm + 0.3 * commission_potential_norm

Commission potential = price * commission_rate * expected attributable units,
i.e. what the creator can actually earn, not just the percentage.
"""

import numpy as np
import pandas as pd
import streamlit as st

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SIM_WEIGHT = 0.7
COMMISSION_WEIGHT = 0.3
# Conservative assumption: a niche-fit video converts ~2% of avg views into
# attributable monthly orders. Mock-level constant, surfaced in the UI.
ATTRIBUTION_RATE = 0.02


@st.cache_resource(show_spinner=False)
def _load_embedder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBED_MODEL, device="cpu")


@st.cache_data(show_spinner=False)
def _embed_catalog(texts: tuple[str, ...]) -> np.ndarray:
    return _load_embedder().encode(list(texts), normalize_embeddings=True)


def rank_products(products: pd.DataFrame, niche_text: str,
                  avg_video_views: int, top_k: int = 5) -> pd.DataFrame:
    """Return top_k products ranked by blended fit score for a creator niche."""
    catalog_texts = tuple(
        f"{r['name']}. {r['category']}. {r['description']}" for _, r in products.iterrows()
    )
    catalog_emb = _embed_catalog(catalog_texts)
    niche_emb = _load_embedder().encode([niche_text], normalize_embeddings=True)[0]

    df = products.copy()
    df["similarity"] = catalog_emb @ niche_emb

    # Earnings a creator could attribute to one decent video per product.
    expected_units = avg_video_views * ATTRIBUTION_RATE
    df["est_monthly_commission_sgd"] = (
        df["price_sgd"] * df["commission_rate"] * expected_units
    ).round(0)

    sim_norm = _minmax(df["similarity"])
    comm_norm = _minmax(df["est_monthly_commission_sgd"])
    df["fit_score"] = (SIM_WEIGHT * sim_norm + COMMISSION_WEIGHT * comm_norm).round(3)

    return df.sort_values("fit_score", ascending=False).head(top_k)


def _minmax(s: pd.Series) -> pd.Series:
    rng = s.max() - s.min()
    return (s - s.min()) / rng if rng else pd.Series(0.5, index=s.index)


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


def category_commission(products: pd.DataFrame) -> dict[str, float]:
    """Category-typical commission = mean commission_rate per category in the catalog.
    Used to estimate earnings for user-added (off-catalog) products."""
    return products.groupby("category")["commission_rate"].mean().round(3).to_dict()
