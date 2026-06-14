"""shoptalkai — Hook Studio (landing page + Module 1).

Turn any product into ranked, scroll-stopping TikTok hooks. The seller describes
their own product (or picks from the catalog), optionally uploads a photo, and
gets hooks written on four proven patterns — scored by an explainable rubric.

Run with:  streamlit run app.py
"""

import pandas as pd
import streamlit as st

from modules.content_scorer import ANGLES, CAPTION_MODELS, caption_image, generate_hooks, score_hooks
from modules.shared import OLLAMA_MODEL, inject_css, load_products, ollama_status, top_nav

st.set_page_config(page_title="shoptalkai — Hook Studio", page_icon="🛍️", layout="wide")
inject_css()
top_nav("studio")

products = load_products()
_BLIP_BASE = next(v for v in CAPTION_MODELS.values() if "blip-image-captioning-base" in v)

def _pattern_tag(s: dict) -> str:
    """Label a hook by its most distinctive pattern (not just its top score —
    rarer patterns like POV/Timeframe/Contrast win so the tag stays faithful)."""
    if s["hook"].lower().lstrip().startswith("pov"):
        return "POV"
    if s["timeframe"] >= 12:
        return "Timeframe"
    if s["contrast"] >= 9:
        return "Contrast"
    if s["sg_relevance"] >= 10:
        return "SG-local"
    if s["specificity"] >= 12:
        return "Hyper-specific"
    return "Punchy"

# ------------------------------------------------------------------- hero
st.markdown(
    """
<div id="studio"></div>
<div class="hero fade-up">
  <div class="hero-glow"></div>
  <div class="hero-badge">⚡ Powered by Llama 3.2 · runs 100% locally</div>
  <div class="hero-title">Turn Products Into <span class="grad">Scroll-Stopping Hooks</span></div>
  <p class="hero-thesis" style="font-size:1.05rem;">
    Describe your product, add a photo, pick a vibe — and get five TikTok hooks built on
    the patterns that actually stop the scroll: contrast, hyper-specificity, timeframe
    tension and POV-as-advice. Every hook is scored so you know which one to shoot.
  </p>
</div>
""",
    unsafe_allow_html=True,
)

# --------------------------------------------------- state + pick callbacks
st.session_state.setdefault("p_name", "")
st.session_state.setdefault("p_desc", "")
st.session_state.setdefault("p_cat", None)

_EXAMPLES = [
    ("Portable Neck Fan", "bladeless rechargeable cooling fan for the SG heat", None),
    ("Reusable Bubble Tea Cup", "leakproof insulated boba cup with a wide straw", None),
    ("Ceramic Hair Curler", "fast-heat ceramic curling wand for salon waves at home", None),
    ("Cooling Gel Pillow", "memory-foam pillow with cooling gel for humid nights", None),
]


def _set_product(name, desc, cat):
    st.session_state["p_name"] = name
    st.session_state["p_desc"] = desc
    st.session_state["p_cat"] = cat


def _set_from_catalog():
    pick = st.session_state.get("catalog_pick")
    if pick and pick != "— Pick from catalog —":
        row = products.loc[products["name"] == pick].iloc[0]
        _set_product(row["name"], row["description"], row["category"])


# ---------------------------------------------------------- generator panel
with st.container(border=True):
    left, right = st.columns([3, 2])
    with left:
        name = st.text_input("Product name", key="p_name", placeholder="e.g. Portable Neck Fan")
        desc = st.text_area(
            "What is it? Who's it for?", key="p_desc", height=96,
            placeholder="bladeless rechargeable fan for the SG heat — for HDB dwellers without aircon",
        )
    with right:
        image_file = st.file_uploader("Add a product photo (optional)",
                                      type=["png", "jpg", "jpeg", "webp"])
        if image_file:
            st.image(image_file, width=190)

    angle = st.pills("Hook angle (vibe)", ANGLES, default="Mix", key="angle") or "Mix"

    go = st.button("✨ Generate hooks", type="primary", use_container_width=True,
                   disabled=not (name and desc))

    st.caption("Try one of these:")
    ex_cols = st.columns(len(_EXAMPLES))
    for col, (nm, ds, ct) in zip(ex_cols, _EXAMPLES):
        col.button(nm, key=f"ex_{nm}", use_container_width=True,
                   on_click=_set_product, args=(nm, ds, ct))

    st.selectbox("Or pick from the real catalog", ["— Pick from catalog —"] + list(products["name"]),
                 key="catalog_pick", on_change=_set_from_catalog)

# ----------------------------------------------------------------- pipeline
if go:
    caption = None
    if image_file:
        from PIL import Image

        with st.spinner("Reading your product photo on CPU (first run downloads the model)…"):
            caption = caption_image(Image.open(image_file).convert("RGB"), _BLIP_BASE)
        st.caption(f"🖼️ Vision model sees: *{caption}*")

    with st.spinner(f"Writing **{angle}** hooks for *{name}* — first LLM run loads the model…"):
        hooks, source = generate_hooks(name, desc, caption,
                                       category=st.session_state.get("p_cat"), angle=angle)
    scored = score_hooks(hooks)
    best = scored[0]

    if source == "llama3":
        st.caption(f"✨ Written by `{OLLAMA_MODEL}` running locally via Ollama.")
    else:
        st.caption("⚠️ Local LLM offline — these are **product-tailored template hooks**. "
                   "Run `ollama serve` (model `" + OLLAMA_MODEL + "`) for AI-written variants.")

    st.markdown(
        f'<div class="best-hook fade-up"><div class="score">{best["total"]}</div>'
        f'<div class="lbl">Top hook · {_pattern_tag(best)}</div>'
        f'<div class="txt">{best["hook"]}</div></div>',
        unsafe_allow_html=True,
    )

    rows = "".join(
        f'<div class="hook-row"><span class="hook-rank">{i}</span>'
        f'<span class="hook-text">{s["hook"]}</span>'
        f'<span class="hook-tag">{_pattern_tag(s)}</span>'
        f'<span class="hook-score">{s["total"]}</span></div>'
        for i, s in enumerate(scored[1:], start=2)
    )
    st.markdown(f'<div class="fade-up">{rows}</div>', unsafe_allow_html=True)

    with st.expander("Why these scores? (explainable rubric)"):
        df = pd.DataFrame(scored)[
            ["hook", "contrast", "specificity", "timeframe", "sg_relevance", "brevity", "total"]
        ]
        st.dataframe(
            df, use_container_width=True, hide_index=True,
            column_config={"total": st.column_config.ProgressColumn(
                "total", min_value=0, max_value=100, format="%d")},
        )
        st.caption(
            "Each hook is scored on the patterns that drive watch-through: **contrast/"
            "tension**, **hyper-specificity**, **timeframe**, **SG-local** relevance and "
            "spoken-hook **brevity**. Graduated, not binary — so the best hook stands out."
        )

# ------------------------------------------------------------------- footer
_ollama = ollama_status()
_state = "🟢 ready" if _ollama["model_ready"] else ("🟡 server up, model not pulled"
                                                    if _ollama["server"] else "🔴 offline (template mode)")
st.divider()
st.caption(f"Local AI · Ollama ({OLLAMA_MODEL}): {_state}  ·  BLIP-base vision · MiniLM · DistilBERT. "
           "No paid APIs. Product catalog is real (Kaggle via MCP); SG content signals are seeded mock data.")
