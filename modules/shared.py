"""Shared helpers: data loading, Ollama detection, business-framing callouts."""

import os
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
OLLAMA_URL = "http://localhost:11434"
# Default to a 3B model: it fits ~8 GB machines without swapping and keeps
# llama.cpp + Metal acceleration. Override with the OLLAMA_MODEL env var.
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2:3b")


# ===========================================================================
#  Design system — TikTok-flavoured glassmorphism (cyan #25F4EE / red #FE2C55)
#  Style + font pairing (Space Grotesk / DM Sans) sourced from the ui-ux-pro-max
#  design intelligence; brand palette overrides the generic dashboard blue.
# ===========================================================================

# Inline Lucide-style SVG icons (24×24, stroke = currentColor) — no emoji icons.
ICONS = {
    "scorer": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M20.2 6 3 11l-.9-2.4c-.3-1.1.3-2.2 1.3-2.5l13.5-4c1.1-.3 2.2.3 2.5 1.3Z"/>'
        '<path d="m6.2 5.3 3.1 3.9"/><path d="m12.4 3.4 3.1 4"/>'
        '<path d="M3 11h18v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2Z"/></svg>'
    ),
    "matcher": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/>'
        '<path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/></svg>'
    ),
    "dashboard": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M3 3v18h18"/><path d="M18 17V9"/><path d="M13 17V5"/><path d="M8 17v-3"/></svg>'
    ),
    "logo": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" '
        'stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M4 11a8 8 0 1 1 1.6 4.8L4 20l1.2-3.6"/><path d="M9 10h.01"/>'
        '<path d="M13 10h.01"/></svg>'
    ),
}

_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=DM+Sans:wght@400;500;600;700&display=swap');

:root{
  --cyan:#25F4EE; --red:#FE2C55;
  --text:#ECEDF2; --muted:#9aa0b4; --soft:#a7adc0;
  --glass:rgba(255,255,255,0.05); --stroke:rgba(255,255,255,0.10); --stroke-2:rgba(255,255,255,0.17);
}

/* ---------- canvas ---------- */
.stApp{
  background:
    radial-gradient(1100px 600px at 10% -10%, rgba(37,244,238,0.10), transparent 60%),
    radial-gradient(1000px 620px at 92% 2%, rgba(254,44,85,0.10), transparent 58%),
    linear-gradient(180deg,#070810 0%, #0a0b14 45%, #070810 100%);
  background-attachment:fixed;
}
[data-testid="stHeader"]{ display:none; }
/* top navbar replaces the sidebar nav */
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"]{ display:none !important; }
.block-container{ max-width:1180px; padding-top:0; }

/* ---------- typography ---------- */
html, body, .stApp, .stMarkdown, [data-testid="stMarkdownContainer"],
button, input, textarea, select{ font-family:'DM Sans',sans-serif; color:var(--text); }
h1,h2,h3,h4{ font-family:'Space Grotesk',sans-serif !important; letter-spacing:-0.02em; color:#fff; }
/* keep Streamlit's Material Symbols icon ligatures intact (sidebar arrow etc.) */
[data-testid="stIconMaterial"]{ font-family:'Material Symbols Rounded' !important; }
.stMarkdown p{ color:#c7ccdb; line-height:1.6; }
a{ color:var(--cyan); text-decoration:none; }
hr{ border:none !important; height:1px;
    background:linear-gradient(90deg,transparent,rgba(255,255,255,.14),transparent); }
[data-testid="stCaptionContainer"], .stCaption{ color:var(--muted) !important; }

/* ---------- metrics as glass cards ---------- */
[data-testid="stMetric"]{
  background:linear-gradient(160deg, rgba(255,255,255,0.06), rgba(255,255,255,0.02));
  border:1px solid var(--stroke); border-radius:16px; padding:16px 18px;
  backdrop-filter:blur(12px); -webkit-backdrop-filter:blur(12px);
  transition:transform .2s ease, border-color .2s ease;
}
[data-testid="stMetric"]:hover{ transform:translateY(-3px); border-color:var(--stroke-2); }
[data-testid="stMetricValue"]{ font-family:'Space Grotesk',sans-serif; font-weight:600; color:#fff;
  font-size:1.9rem; line-height:1.15; white-space:normal; overflow:visible; }
[data-testid="stMetricLabel"] p{ color:var(--muted) !important; }

/* ---------- buttons ---------- */
.stButton > button{
  border-radius:12px; font-family:'Space Grotesk',sans-serif; font-weight:600;
  border:1px solid var(--stroke-2); transition:transform .15s ease, box-shadow .2s ease;
}
.stButton > button[kind="primary"]{
  background:linear-gradient(92deg,var(--cyan),var(--red)); color:#07070c; border:none;
}
.stButton > button[kind="primary"]:hover{
  transform:translateY(-2px); box-shadow:0 12px 32px -10px rgba(37,244,238,.5);
}

/* ---------- page links / nav ---------- */
[data-testid="stPageLink-NavLink"]{
  background:var(--glass); border:1px solid var(--stroke); border-radius:12px;
  padding:8px 12px; transition:all .2s ease;
}
[data-testid="stPageLink-NavLink"]:hover{
  border-color:var(--cyan); background:rgba(37,244,238,.08); transform:translateX(3px);
}

/* ---------- alerts, expanders, sidebar ---------- */
[data-testid="stAlert"]{ border-radius:14px; backdrop-filter:blur(10px); }
[data-testid="stExpander"]{ border:1px solid var(--stroke); border-radius:14px; background:var(--glass); }
[data-testid="stExpander"] summary{ color:var(--text); }
[data-testid="stSidebar"]{ background:rgba(9,10,17,.78); backdrop-filter:blur(16px);
  border-right:1px solid var(--stroke); }

/* ---------- hero ---------- */
.hero{ position:relative; overflow:hidden; padding:46px 44px; margin-bottom:26px;
  background:var(--glass); border:1px solid var(--stroke); border-radius:22px;
  backdrop-filter:blur(16px); -webkit-backdrop-filter:blur(16px); }
.hero-glow{ position:absolute; inset:-45% -10% auto -10%; height:360px; pointer-events:none;
  background:radial-gradient(60% 100% at 20% 0,rgba(37,244,238,.34),transparent 60%),
            radial-gradient(60% 100% at 85% 0,rgba(254,44,85,.30),transparent 60%);
  filter:blur(22px); animation:glow 6s ease-in-out infinite; }
.hero-badge{ position:relative; display:inline-block; font-size:.74rem; letter-spacing:.13em;
  text-transform:uppercase; color:var(--cyan); border:1px solid rgba(37,244,238,.32);
  border-radius:999px; padding:5px 13px; }
.hero-title{ position:relative; font-family:'Space Grotesk',sans-serif; font-size:4rem;
  font-weight:700; margin:.55rem 0 0; line-height:1; }
.grad{ background:linear-gradient(92deg,var(--cyan),var(--red));
  -webkit-background-clip:text; background-clip:text; color:transparent; }
.hero-sub{ position:relative; font-family:'Space Grotesk',sans-serif; font-weight:500;
  font-size:1.28rem; color:#fff; margin:.5rem 0 0; }
.hero-thesis{ position:relative; max-width:700px; color:#aeb4c6; margin:.7rem 0 1.15rem; line-height:1.6; }
.hero-pills{ position:relative; display:flex; gap:10px; flex-wrap:wrap; }
.pill{ font-size:.82rem; color:#c7ccdb; background:var(--glass); border:1px solid var(--stroke);
  border-radius:999px; padding:6px 13px; }
.pill.cy{ color:var(--cyan); border-color:rgba(37,244,238,.30); }
.pill b{ color:#fff; }

/* ---------- module grid (clickable glass cards) ---------- */
.mod-grid{ display:grid; grid-template-columns:repeat(3,1fr); gap:18px; margin:4px 0 6px; }
@media (max-width:900px){ .mod-grid{ grid-template-columns:1fr; } }
.mod-card{ display:block; position:relative; overflow:hidden; text-decoration:none; color:inherit;
  background:linear-gradient(165deg,rgba(255,255,255,.06),rgba(255,255,255,.02));
  border:1px solid var(--stroke); border-radius:18px; padding:22px 22px 20px;
  backdrop-filter:blur(14px); -webkit-backdrop-filter:blur(14px);
  transition:transform .25s ease, border-color .25s ease, box-shadow .25s ease; }
.mod-card::before{ content:""; position:absolute; inset:0 0 auto 0; height:2px; opacity:0;
  background:linear-gradient(90deg,var(--cyan),var(--red)); transition:opacity .25s; }
.mod-card:hover{ transform:translateY(-6px); border-color:var(--stroke-2);
  box-shadow:0 24px 52px -24px rgba(37,244,238,.4); }
.mod-card:hover::before{ opacity:1; }
.mod-card:hover .mod-cta{ color:var(--cyan); }
.mod-card:hover .mod-cta span{ transform:translateX(4px); }
.mod-ico{ width:46px; height:46px; border-radius:13px; display:grid; place-items:center;
  background:rgba(37,244,238,.10); border:1px solid rgba(37,244,238,.26); color:var(--cyan); margin-bottom:14px; }
.mod-ico svg{ width:24px; height:24px; }
.mod-no{ position:absolute; top:18px; right:20px; font-family:'Space Grotesk',sans-serif;
  font-weight:700; font-size:1.05rem; color:rgba(255,255,255,.14); }
.mod-card, .mod-card:hover, .mod-card h3, .mod-card p, .mod-cta{ text-decoration:none !important; }
.mod-card h3{ margin:.1rem 0 .45rem; font-size:1.18rem; color:#fff !important; }
.mod-card p{ color:var(--soft) !important; font-size:.92rem; line-height:1.55; margin:0 0 1rem; }
.mod-cta{ display:inline-flex; align-items:center; gap:6px; font-family:'Space Grotesk',sans-serif;
  font-weight:600; color:#dfe3ee !important; transition:color .2s; }
.mod-card:hover .mod-cta{ color:var(--cyan) !important; }
.mod-cta span{ display:inline-block; transition:transform .2s; }

/* ---------- page header ---------- */
.pg-head{ display:flex; gap:16px; align-items:center; margin:.1rem 0 1.4rem; }
.pg-ico{ width:54px; height:54px; border-radius:15px; display:grid; place-items:center; flex:none;
  background:linear-gradient(150deg,rgba(37,244,238,.18),rgba(254,44,85,.16));
  border:1px solid var(--stroke-2); color:#fff; }
.pg-ico svg{ width:28px; height:28px; }
.pg-title{ margin:0; font-size:2rem; }
.pg-sub{ margin:.3rem 0 0; color:var(--soft); max-width:780px; line-height:1.55; }

/* ---------- section label ---------- */
.sect-label{ font-family:'Space Grotesk',sans-serif; font-weight:600; font-size:.76rem;
  letter-spacing:.15em; text-transform:uppercase; color:var(--muted); margin:1.4rem 0 .5rem; }

/* ---------- impact strip (replaces verbose callout) ---------- */
.impact{ display:flex; gap:14px; align-items:flex-start; margin:1.6rem 0 .3rem;
  background:linear-gradient(100deg,rgba(37,244,238,.08),rgba(254,44,85,.07));
  border:1px solid var(--stroke); border-left:3px solid var(--cyan); border-radius:14px;
  padding:15px 18px; backdrop-filter:blur(12px); }
.impact-tag{ font-family:'Space Grotesk',sans-serif; font-weight:700; font-size:.7rem;
  letter-spacing:.13em; color:var(--cyan); border:1px solid rgba(37,244,238,.3);
  border-radius:8px; padding:4px 9px; white-space:nowrap; flex:none; }
.impact-body{ color:#cdd2e0; font-size:.95rem; line-height:1.5; }
.impact-body b{ color:#fff; }

/* ---------- top navbar ---------- */
.topnav{ position:sticky; top:0; z-index:1000; display:flex; align-items:center; gap:8px;
  margin:0 calc(50% - 50vw) 1.9rem; padding:13px max(24px, calc(50vw - 588px));
  background:rgba(7,8,14,0.74); backdrop-filter:blur(18px); -webkit-backdrop-filter:blur(18px);
  border-bottom:1px solid var(--stroke); }
.nav-logo{ display:flex; align-items:center; gap:10px; font-family:'Space Grotesk',sans-serif;
  font-weight:700; font-size:1.18rem; color:#fff !important; text-decoration:none !important; }
.logo-badge{ width:30px; height:30px; border-radius:9px; display:grid; place-items:center;
  background:linear-gradient(135deg,var(--cyan),var(--red)); color:#07070c; }
.logo-badge svg{ width:18px; height:18px; }
.nav-links{ display:flex; gap:4px; margin-left:20px; }
.nav-link{ color:#b9bed0 !important; text-decoration:none !important; font-weight:500;
  font-size:.95rem; padding:7px 13px; border-radius:9px; transition:all .2s; }
.nav-link:hover{ color:#fff !important; background:var(--glass); }
.nav-link.active{ color:#fff !important; background:rgba(37,244,238,.10);
  border:1px solid rgba(37,244,238,.25); }
.nav-cta{ margin-left:auto; font-family:'Space Grotesk',sans-serif; font-weight:600; font-size:.95rem;
  color:#07070c !important; text-decoration:none !important;
  background:linear-gradient(92deg,var(--cyan),var(--red)); padding:9px 18px; border-radius:11px;
  transition:transform .15s ease, box-shadow .2s ease; }
.nav-cta:hover{ transform:translateY(-1px); box-shadow:0 10px 26px -8px rgba(254,44,85,.5); }
@media (max-width:780px){ .nav-links{ display:none; } }

/* ---------- generator inputs ---------- */
.stTextInput input, .stTextArea textarea{
  background:var(--glass) !important; border:1px solid var(--stroke) !important;
  border-radius:12px !important; color:var(--text) !important; }
.stTextInput input:focus, .stTextArea textarea:focus{
  border-color:var(--cyan) !important; box-shadow:0 0 0 2px rgba(37,244,238,.15) !important; }
[data-testid="stFileUploaderDropzone"]{ background:var(--glass); border:1px dashed var(--stroke);
  border-radius:14px; }
/* secondary buttons (examples / catalog) as glass chips */
.stButton > button[kind="secondary"]{ background:var(--glass); color:#dfe3ee;
  border:1px solid var(--stroke); }
.stButton > button[kind="secondary"]:hover{ border-color:var(--cyan); color:#fff;
  background:rgba(37,244,238,.08); }

/* ---------- hook result cards ---------- */
.best-hook{ position:relative; overflow:hidden; margin:.4rem 0 1.1rem; padding:22px 24px;
  border-radius:18px; border:1px solid rgba(37,244,238,.28);
  background:linear-gradient(100deg,rgba(37,244,238,.10),rgba(254,44,85,.08));
  backdrop-filter:blur(12px); }
.best-hook .lbl{ font-family:'Space Grotesk',sans-serif; font-weight:700; font-size:.7rem;
  letter-spacing:.14em; text-transform:uppercase; color:var(--cyan); }
.best-hook .txt{ font-family:'Space Grotesk',sans-serif; font-weight:600; font-size:1.5rem;
  color:#fff; margin:.35rem 0 0; line-height:1.25; }
.best-hook .score{ position:absolute; top:18px; right:22px; font-family:'Space Grotesk',sans-serif;
  font-weight:700; font-size:2rem; background:linear-gradient(92deg,var(--cyan),var(--red));
  -webkit-background-clip:text; background-clip:text; color:transparent; }
.hook-row{ display:flex; align-items:center; gap:16px; padding:13px 16px; margin-bottom:9px;
  border:1px solid var(--stroke); border-radius:13px; background:var(--glass);
  transition:transform .18s ease, border-color .18s ease; }
.hook-row:hover{ transform:translateX(3px); border-color:var(--stroke-2); }
.hook-rank{ font-family:'Space Grotesk',sans-serif; font-weight:700; color:rgba(255,255,255,.25);
  font-size:1.05rem; width:26px; flex:none; }
.hook-text{ flex:1; color:#e7eaf2; font-size:1rem; }
.hook-tag{ font-size:.72rem; color:var(--cyan); border:1px solid rgba(37,244,238,.28);
  border-radius:999px; padding:3px 10px; white-space:nowrap; flex:none; }
.hook-score{ font-family:'Space Grotesk',sans-serif; font-weight:700; font-size:1.15rem;
  color:#fff; width:42px; text-align:right; flex:none; }

/* ---------- motion ---------- */
@keyframes fadeUp{ from{opacity:0; transform:translateY(14px);} to{opacity:1; transform:translateY(0);} }
@keyframes glow{ 0%,100%{opacity:.55;} 50%{opacity:.95;} }
.fade-up{ animation:fadeUp .6s ease both; }
.d1{ animation-delay:.08s; } .d2{ animation-delay:.16s; } .d3{ animation-delay:.24s; }

@media (prefers-reduced-motion: reduce){
  *{ animation:none !important; transition:none !important; }
}
</style>
"""


def inject_css() -> None:
    """Inject the global glassmorphism design system. Call once per page,
    right after st.set_page_config()."""
    st.markdown(_CSS, unsafe_allow_html=True)


_NAV_ITEMS = [
    ("studio", "Hook Studio", "/"),
    ("matcher", "Creator Match", "/Product_Creator_Fit_Matcher"),
    ("dashboard", "Gap Dashboard", "/SG_Gap_Dashboard"),
]


def top_nav(active: str = "studio") -> None:
    """Sticky top navbar (replaces Streamlit's sidebar nav). Render once per page,
    right after inject_css(). `active` is the key of the current page."""
    links = "".join(
        f'<a class="nav-link{" active" if key == active else ""}" target="_self" '
        f'href="{href}">{label}</a>'
        for key, label, href in _NAV_ITEMS
    )
    st.markdown(
        f'<div class="topnav">'
        f'<a class="nav-logo" target="_self" href="/">'
        f'<span class="logo-badge">{ICONS["logo"]}</span>'
        f'shop<span class="grad">talk</span>ai</a>'
        f'<div class="nav-links">{links}</div>'
        f'<a class="nav-cta" target="_self" href="/#studio">Start Creating</a>'
        f'</div>',
        unsafe_allow_html=True,
    )


def page_header(title: str, subtitle: str, icon: str = "scorer") -> None:
    """Premium page header: gradient glass icon tile + title + tight subtitle."""
    st.markdown(
        f'<div class="pg-head fade-up"><div class="pg-ico">{ICONS.get(icon, "")}</div>'
        f'<div><h1 class="pg-title">{title}</h1>'
        f'<p class="pg-sub">{subtitle}</p></div></div>',
        unsafe_allow_html=True,
    )


def style_altair(chart):
    """Apply the dark glass theme to an Altair chart (transparent bg, light
    axes/legend, brand fonts). Works on single and faceted charts."""
    return (
        chart
        .configure(background="transparent")
        .configure_view(strokeWidth=0)
        .configure_axis(
            labelColor="#9aa0b4", titleColor="#c7ccdb",
            gridColor="rgba(255,255,255,0.06)", domainColor="rgba(255,255,255,0.14)",
            tickColor="rgba(255,255,255,0.14)",
            labelFont="DM Sans", titleFont="Space Grotesk", titleFontWeight=600,
        )
        .configure_legend(labelColor="#9aa0b4", titleColor="#c7ccdb", labelFont="DM Sans")
        .configure_title(color="#ffffff", font="Space Grotesk", fontSize=15)
        .configure_header(labelColor="#9aa0b4", titleColor="#c7ccdb")
    )


@st.cache_data
def load_products() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "products.csv")


@st.cache_data
def load_creators() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "creators.csv")


@st.cache_data
def load_reviews() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "sg_reviews.csv")


@st.cache_data
def load_hashtags() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "hashtag_volumes.csv")


@st.cache_data
def load_channel_revenue() -> pd.DataFrame:
    """Real category × channel net revenue, derived from the Kaggle sales.csv
    (rajhkumarr/e-commerce-and-retail-supply-chain) by data/adapt_kaggle.py."""
    return pd.read_csv(DATA_DIR / "channel_revenue.csv")


def ollama_status(timeout: float = 1.5) -> dict:
    """Three-state Ollama health check.

    Returns {server, model_ready, models}: the server can be up while the
    target model is still unpulled, and the two need different UI messages.
    """
    try:
        resp = requests.get(f"{OLLAMA_URL}/api/tags", timeout=timeout)
        resp.raise_for_status()
    except requests.RequestException:
        return {"server": False, "model_ready": False, "models": []}
    models = [m["name"] for m in resp.json().get("models", [])]
    # The configured tag and its fully-qualified variant both count, e.g.
    # "llama3.2:3b" and "llama3.2:3b-instruct-q4_K_M".
    ready = any(name == OLLAMA_MODEL or name.startswith(OLLAMA_MODEL + "-")
                for name in models)
    return {"server": True, "model_ready": ready, "models": models}


def ollama_available(timeout: float = 1.5) -> bool:
    """True only if the server is up AND the target model is pulled."""
    return ollama_status(timeout)["model_ready"]


def ollama_generate(prompt: str, system: str = "", temperature: float = 0.8,
                    timeout: int = 300) -> str:
    """Single-shot generation against the local quantised Llama model."""
    resp = requests.post(
        f"{OLLAMA_URL}/api/generate",
        json={
            "model": OLLAMA_MODEL,
            "prompt": prompt,
            "system": system,
            "stream": False,
            "options": {"temperature": temperature},
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    return resp.json()["response"].strip()


def business_callout(title: str, body: str) -> None:
    """Every module ends with one of these: a tight, stakeholder-ready 'so what'
    for SG GMV. Rendered as a glass impact strip — one punchy line, not a wall."""
    st.markdown(
        f'<div class="impact fade-up"><span class="impact-tag">IMPACT</span>'
        f'<span class="impact-body"><b>{title}.</b> {body}</span></div>',
        unsafe_allow_html=True,
    )


def fallback_banner(what: str, fix: str) -> None:
    st.warning(f"⚠️ **Fallback mode:** {what}\n\n*To enable the full pipeline:* {fix}")
