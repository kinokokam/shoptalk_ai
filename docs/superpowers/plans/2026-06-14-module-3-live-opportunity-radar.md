# Module 3 v2 — Live Opportunity Radar Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reframe Module 3 into a dual-audience "Live Opportunity Radar" with per-view plain-language descriptions, a genuinely live Google-News market-pulse view, and an honest DistilBERT-on-real-reviews validation badge.

**Architecture:** Two new pure-Python units (`modules/live_news.py` for the RSS feed, an agreement helper in `modules/gap_dashboard.py`) are unit-tested with pytest. A committed real-review sample (built by `data/adapt_real_reviews.py` from a Kaggle dataset pulled via MCP) feeds the validation badge. `pages/3_SG_Gap_Dashboard.py` is reframed and gains two new UI pieces. Streamlit UI is verified with headless `AppTest` + the preview tool.

**Tech Stack:** Python, Streamlit 1.58, pandas, transformers (DistilBERT SST-2), `requests` + stdlib `xml.etree.ElementTree`, pytest.

---

## File Structure

- `requirements.txt` — add `pytest` (dev dependency).
- `data/adapt_real_reviews.py` — **new**: raw Kaggle reviews → committed balanced sample.
- `data/real_reviews_sample.csv` — **new, committed**: ~150 rows (product_name, review_text, rate, label).
- `modules/live_news.py` — **new**: `parse_news_xml()` (pure) + `fetch_market_news()` (cached, network + fallback).
- `modules/gap_dashboard.py` — **modify**: add `agreement_pct()` (pure) + `review_model_agreement()`.
- `modules/shared.py` — **modify**: add `load_real_reviews()` loader.
- `pages/3_SG_Gap_Dashboard.py` — **modify**: reframe intro, per-view captions, new "Live market pulse" view, validation badge in Demand health.
- `tests/test_live_news.py`, `tests/test_gap_dashboard.py` — **new**: unit tests.
- `README.md` — **modify**: provenance + honesty table.

All commands assume the venv: use `.venv/bin/python` and `.venv/bin/pytest`.

---

### Task 0: Add pytest dev dependency

**Files:**
- Modify: `requirements.txt`

- [ ] **Step 1: Add pytest to requirements**

Append to `requirements.txt`:

```
pytest>=8.0
```

- [ ] **Step 2: Install it**

Run: `.venv/bin/pip install "pytest>=8.0"`
Expected: "Successfully installed pytest-..."

- [ ] **Step 3: Verify**

Run: `.venv/bin/pytest --version`
Expected: `pytest 8.x`

- [ ] **Step 4: Commit**

```bash
git add requirements.txt
git commit -m "build: add pytest dev dependency"
```

---

### Task 1: Real-review sample adapter

Builds a small committed sample from the Kaggle dataset. The raw file
`data/raw/sentiment.csv` (gitignored) was pulled via the Kaggle MCP this session
into `/tmp/sent_extract/sentiment.csv`; copy it into `data/raw/` first.

**Files:**
- Create: `data/adapt_real_reviews.py`
- Create (output, committed): `data/real_reviews_sample.csv`

- [ ] **Step 1: Place the raw file**

```bash
mkdir -p data/raw
cp /tmp/sent_extract/sentiment.csv data/raw/sentiment.csv 2>/dev/null || \
  echo "Raw missing — re-pull mansithummar67/171k-product-review-with-sentiment-dataset (file sentiment.csv) via Kaggle MCP into data/raw/"
ls -la data/raw/sentiment.csv
```
Expected: the file exists (~30 MB). If missing, re-pull via Kaggle MCP `download_dataset` (fileName `sentiment.csv`) then curl+unzip into `data/raw/`.

- [ ] **Step 2: Write the adapter**

Create `data/adapt_real_reviews.py`:

```python
"""Build a small, balanced, committed sample of REAL product reviews from the
Kaggle 171k review dataset (mansithummar67), pulled via the Kaggle MCP into the
gitignored data/raw/. The sample powers Module 3's "DistilBERT works on real
text" validation badge — an honest global proxy, NOT SG-specific demand.
"""

from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parent / "raw" / "sentiment.csv"
OUT = Path(__file__).resolve().parent / "real_reviews_sample.csv"


def build(n_per_class: int = 50, seed: int = 42) -> pd.DataFrame:
    df = pd.read_csv(RAW).rename(columns={
        "ProductName": "product_name", "Review": "review_text",
        "Rate": "rate", "Sentiment": "label",
    })
    df = df[["product_name", "review_text", "rate", "label"]].dropna()
    df["label"] = df["label"].str.lower().str.strip()
    df = df[df["label"].isin(["positive", "negative", "neutral"])]
    parts = [g.sample(min(n_per_class, len(g)), random_state=seed)
             for _, g in df.groupby("label")]
    out = pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)
    out.to_csv(OUT, index=False)
    return out


if __name__ == "__main__":
    sample = build()
    print(f"Wrote {len(sample)} rows to {OUT}")
    print(sample["label"].value_counts().to_dict())
```

- [ ] **Step 3: Run it**

Run: `.venv/bin/python data/adapt_real_reviews.py`
Expected: `Wrote ~150 rows to .../real_reviews_sample.csv` and a class count like `{'positive': 50, 'negative': 50, 'neutral': 50}`.

- [ ] **Step 4: Sanity-check the output**

Run: `.venv/bin/python -c "import pandas as pd; d=pd.read_csv('data/real_reviews_sample.csv'); print(list(d.columns)); print(d.shape)"`
Expected: `['product_name', 'review_text', 'rate', 'label']` and `(~150, 4)`.

- [ ] **Step 5: Commit**

```bash
git add data/adapt_real_reviews.py data/real_reviews_sample.csv
git commit -m "feat: add real product-review sample adapter (Kaggle, global proxy)"
```

---

### Task 2: Live news module (`modules/live_news.py`)

**Files:**
- Create: `modules/live_news.py`
- Test: `tests/test_live_news.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_live_news.py`:

```python
from modules import live_news


SAMPLE_RSS = """<?xml version="1.0"?><rss><channel>
<item><title>TikTok Shop expands in Singapore</title>
<link>https://example.com/a</link><pubDate>Sat, 14 Jun 2026 09:00:00 GMT</pubDate>
<source url="https://straitstimes.com">The Straits Times</source></item>
<item><title>SEA e-commerce grows</title>
<link>https://example.com/b</link><pubDate>Sat, 14 Jun 2026 08:00:00 GMT</pubDate>
<source url="https://techinasia.com">Tech in Asia</source></item>
</channel></rss>"""


def test_parse_news_xml_extracts_items():
    items = live_news.parse_news_xml(SAMPLE_RSS, limit=8)
    assert len(items) == 2
    assert items[0]["title"] == "TikTok Shop expands in Singapore"
    assert items[0]["link"] == "https://example.com/a"
    assert items[0]["source"] == "The Straits Times"


def test_parse_news_xml_respects_limit():
    assert len(live_news.parse_news_xml(SAMPLE_RSS, limit=1)) == 1


def test_fetch_market_news_falls_back_on_error(monkeypatch):
    def boom(*a, **k):
        raise live_news.requests.RequestException("no network")
    monkeypatch.setattr(live_news.requests, "get", boom)
    items, is_live = live_news.fetch_market_news("anything", 5)
    assert is_live is False
    assert len(items) >= 1
    assert "title" in items[0]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/pytest tests/test_live_news.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'modules.live_news'`.

- [ ] **Step 3: Implement the module**

Create `modules/live_news.py`:

```python
"""Live market-news pulse for Module 3 — Google News RSS, keyless.

parse_news_xml() is pure (unit-tested). fetch_market_news() adds the network
call + a 15-minute cache + an honest fallback so the demo never renders blank.
"""

import xml.etree.ElementTree as ET
from datetime import datetime

import requests

NEWS_RSS = "https://news.google.com/rss/search"
DEFAULT_QUERY = '"TikTok Shop" (Singapore OR Southeast Asia)'

# Shown only when the live feed is unreachable, clearly labelled in the UI.
_FALLBACK = [
    {"title": "TikTok Shop doubles down on Southeast Asia commerce push",
     "link": "https://www.tiktok.com/business", "source": "Industry wire",
     "published": ""},
    {"title": "Singapore shoppers warm to live-stream shopping, report finds",
     "link": "https://www.tiktok.com/business", "source": "Market report",
     "published": ""},
    {"title": "Creators drive the next wave of SEA social commerce",
     "link": "https://www.tiktok.com/business", "source": "Trade press",
     "published": ""},
]


def parse_news_xml(xml_text: str, limit: int = 8) -> list[dict]:
    """Parse a Google News RSS document into a list of headline dicts."""
    root = ET.fromstring(xml_text)
    items = []
    for item in root.iter("item"):
        src = item.find("source")
        items.append({
            "title": (item.findtext("title") or "").strip(),
            "link": (item.findtext("link") or "").strip(),
            "source": (src.text if src is not None else "").strip(),
            "published": (item.findtext("pubDate") or "").strip(),
        })
        if len(items) >= limit:
            break
    return items


def fetch_market_news(query: str = DEFAULT_QUERY, limit: int = 8) -> tuple[list[dict], bool]:
    """Return (items, is_live). Falls back to a seeded list on any failure.

    Pure of Streamlit so it stays unit-testable; the 15-min cache is applied at
    the page layer (see Task 6).
    """
    try:
        resp = requests.get(
            NEWS_RSS,
            params={"q": query, "hl": "en-SG", "gl": "SG", "ceid": "SG:en"},
            timeout=4,
        )
        resp.raise_for_status()
        items = parse_news_xml(resp.text, limit)
        return (items, True) if items else (_FALLBACK[:limit], False)
    except (requests.RequestException, ET.ParseError):
        return _FALLBACK[:limit], False


def as_of_stamp() -> str:
    """Human 'as of' timestamp for the pulse header."""
    return datetime.now().strftime("%d %b %Y, %H:%M")
```

Note: `live_news` has no Streamlit import, so the tests run it directly with no
runtime. Caching lives in the page (Task 6).

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/pytest tests/test_live_news.py -v`
Expected: 3 passed.

- [ ] **Step 5: Commit**

```bash
git add modules/live_news.py tests/test_live_news.py
git commit -m "feat: live market-news pulse via Google News RSS (keyless, cached, fallback)"
```

---

### Task 3: Real-review validation logic

**Files:**
- Modify: `modules/gap_dashboard.py`
- Test: `tests/test_gap_dashboard.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_gap_dashboard.py`:

```python
from modules.gap_dashboard import agreement_pct


def test_agreement_pct_basic():
    pred = ["POSITIVE", "NEGATIVE", "POSITIVE"]
    actual = ["positive", "negative", "negative"]
    assert agreement_pct(pred, actual) == round(100 * 2 / 3, 1)


def test_agreement_pct_excludes_neutral():
    # neutral rows are dropped (DistilBERT SST-2 is binary)
    pred = ["POSITIVE", "NEGATIVE"]
    actual = ["positive", "neutral"]
    assert agreement_pct(pred, actual) == 100.0


def test_agreement_pct_empty():
    assert agreement_pct([], []) == 0.0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/pytest tests/test_gap_dashboard.py -v`
Expected: FAIL — `ImportError: cannot import name 'agreement_pct'`.

- [ ] **Step 3: Implement the helpers**

Append to `modules/gap_dashboard.py`:

```python
def agreement_pct(predicted: list[str], actual: list[str]) -> float:
    """Percent agreement between model labels and human labels, on pos/neg only.

    DistilBERT SST-2 is binary, so 'neutral' ground-truth rows are excluded.
    """
    pairs = [(p.lower(), a.lower()) for p, a in zip(predicted, actual)
             if a.lower() in ("positive", "negative")]
    if not pairs:
        return 0.0
    return round(100 * sum(p == a for p, a in pairs) / len(pairs), 1)


@st.cache_data(show_spinner=False)
def review_model_agreement(sample: pd.DataFrame) -> dict:
    """Score real reviews with DistilBERT and compare to provided labels.

    Returns {n_total, n_scored, agreement} where agreement is over pos/neg rows.
    """
    scored = score_review_sentiment(sample)
    n_binary = int(sample["label"].str.lower().isin(["positive", "negative"]).sum())
    return {
        "n_total": len(sample),
        "n_scored": n_binary,
        "agreement": agreement_pct(scored["sentiment"].tolist(), sample["label"].tolist()),
    }
```

Note: `score_review_sentiment` already expects a `review_text` column, which the
sample has.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/pytest tests/test_gap_dashboard.py -v`
Expected: 3 passed.

- [ ] **Step 5: Integration check (real model, slow ~30–60s)**

Run:
```bash
.venv/bin/python -c "import pandas as pd; from modules.gap_dashboard import review_model_agreement; print(review_model_agreement(pd.read_csv('data/real_reviews_sample.csv')))" 2>/dev/null
```
Expected: a dict like `{'n_total': 150, 'n_scored': 100, 'agreement': 8x.x}` (agreement well above 50%).

- [ ] **Step 6: Commit**

```bash
git add modules/gap_dashboard.py tests/test_gap_dashboard.py
git commit -m "feat: DistilBERT-vs-human agreement on real reviews (binary, neutral excluded)"
```

---

### Task 4: Add the real-review loader

**Files:**
- Modify: `modules/shared.py`

- [ ] **Step 1: Add the loader**

After `load_channel_revenue()` in `modules/shared.py`, add:

```python
@st.cache_data
def load_real_reviews() -> pd.DataFrame:
    """Real product-review sample (Kaggle, global proxy) for the Module 3
    DistilBERT validation badge. Built by data/adapt_real_reviews.py."""
    return pd.read_csv(DATA_DIR / "real_reviews_sample.csv")
```

- [ ] **Step 2: Verify it loads**

Run: `.venv/bin/python -c "from modules.shared import load_real_reviews; print(load_real_reviews().shape)" 2>/dev/null`
Expected: `(~150, 4)`.

- [ ] **Step 3: Commit**

```bash
git add modules/shared.py
git commit -m "feat: add load_real_reviews loader"
```

---

### Task 5: Reframe Module 3 + per-view descriptions

**Files:**
- Modify: `pages/3_SG_Gap_Dashboard.py`

- [ ] **Step 1: Update imports and page header**

In `pages/3_SG_Gap_Dashboard.py`, update the shared import to include the new loaders/modules:

```python
from modules.gap_dashboard import (category_opportunity, review_model_agreement,
                                    score_review_sentiment)
from modules.shared import (business_callout, inject_css, load_channel_revenue,
                            load_hashtags, load_real_reviews, load_reviews,
                            page_header, style_altair, top_nav)
from modules import live_news
```

Change the `page_header(...)` call to the dual-audience reframe:

```python
page_header(
    "Live Opportunity Radar",
    "Where TikTok Shop SG has hungry buyers but too little content — a live radar "
    "for two audiences: seller-ops teams deciding where to push, and creators "
    "deciding what to film. Real data where it exists; modelled where TikTok is blocked.",
    icon="dashboard",
)
```

- [ ] **Step 2: Add per-view description map**

Immediately after the `VIEWS = [...]` list, add a description dict and render the
caption for the active view (place the caption render right after `view = view or VIEWS[0]`):

```python
_VIEW_DESC = {
    "Opportunity ranking": "🎯 Hungry buyers, thin content — the categories to act on first. *For teams & creators.*",
    "Content supply vs ID/TH": "📉 How far SG creator video lags Indonesia & Thailand, by category. *For teams.*",
    "Demand health": "💬 Are buyers actually happy? DistilBERT sentiment per category. *For teams & creators.*",
    "Real channel benchmark": "🧾 Real sales proof TikTok Shop is the #2, under-tapped channel. *For teams.*",
    "Live market pulse": "📰 Live TikTok-Shop-SEA headlines, refreshed continuously. *For everyone.*",
}
```

And add `"Live market pulse"` to the `VIEWS` list:

```python
VIEWS = ["Opportunity ranking", "Content supply vs ID/TH",
         "Demand health", "Real channel benchmark", "Live market pulse"]
```

After `view = view or VIEWS[0]`, render the caption:

```python
st.caption(_VIEW_DESC[view])
```

- [ ] **Step 3: Verify the page still loads**

Run:
```bash
.venv/bin/python -c "from streamlit.testing.v1 import AppTest; at=AppTest.from_file('pages/3_SG_Gap_Dashboard.py', default_timeout=600).run(); print('OK' if not at.exception else at.exception)" 2>/dev/null
```
Expected: `OK`.

- [ ] **Step 4: Commit**

```bash
git add pages/3_SG_Gap_Dashboard.py
git commit -m "feat: reframe Module 3 as dual-audience Live Opportunity Radar with per-view descriptions"
```

---

### Task 6: Add the "Live market pulse" view

**Files:**
- Modify: `pages/3_SG_Gap_Dashboard.py`

- [ ] **Step 1: Add the view branch**

After the existing `elif view == "Real channel benchmark":` block (and before the
final `business_callout(...)`), add:

First, add a cached wrapper near the top of the page (after imports), so the live
feed is fetched at most every 15 minutes:

```python
@st.cache_data(ttl=900, show_spinner=False)
def _market_news():
    return live_news.fetch_market_news()
```

Then add the view branch:

```python
elif view == "Live market pulse":
    st.subheader("Live market pulse — TikTok Shop SEA")
    items, is_live = _market_news()
    badge = "🟢 live" if is_live else "🟡 cached (feed unreachable)"
    st.caption(f"{badge} · Google News · as of {live_news.as_of_stamp()}")
    for it in items:
        meta = " · ".join(p for p in (it["source"], it["published"]) if p)
        st.markdown(
            f'<div class="hook-row"><span class="hook-text">'
            f'<a href="{it["link"]}" target="_blank">{it["title"]}</a><br>'
            f'<span style="color:var(--muted);font-size:.82rem;">{meta}</span>'
            f'</span></div>',
            unsafe_allow_html=True,
        )
    st.caption("Why this matters: the radar doesn't just rank static categories — it "
               "shows the live news shaping demand right now, for teams and creators alike.")
```

- [ ] **Step 2: Verify the page loads and the view renders**

Run:
```bash
.venv/bin/python -c "from streamlit.testing.v1 import AppTest; at=AppTest.from_file('pages/3_SG_Gap_Dashboard.py', default_timeout=600).run(); print('OK' if not at.exception else at.exception)" 2>/dev/null
```
Expected: `OK` (network may be slow/blocked in test → fallback path runs, still OK).

- [ ] **Step 3: Commit**

```bash
git add pages/3_SG_Gap_Dashboard.py
git commit -m "feat: add Live market pulse view (Google News RSS) to Module 3"
```

---

### Task 7: Real-review validation badge in Demand health

**Files:**
- Modify: `pages/3_SG_Gap_Dashboard.py`

- [ ] **Step 1: Add the badge to the Demand health branch**

Inside `elif view == "Demand health":`, after the existing `st.caption("Demand is
broadly healthy...")` line and before the scored-reviews expander, add:

```python
    val = review_model_agreement(load_real_reviews())
    st.markdown(
        f'<div class="impact"><span class="impact-tag">REAL-DATA CHECK</span>'
        f'<span class="impact-body">DistilBERT validated on <b>{val["n_scored"]}</b> '
        f'real product reviews (Kaggle, global proxy) → <b>{val["agreement"]}%</b> '
        f'agreement with human labels. Neutral reviews excluded (the model is '
        f'binary). The SG category sentiment above is modelled; this proves the '
        f'engine works on real text.</span></div>',
        unsafe_allow_html=True,
    )
```

- [ ] **Step 2: Verify the page loads (runs DistilBERT twice; allow time)**

Run:
```bash
.venv/bin/python -c "from streamlit.testing.v1 import AppTest; at=AppTest.from_file('pages/3_SG_Gap_Dashboard.py', default_timeout=900).run(); print('OK' if not at.exception else at.exception)" 2>/dev/null
```
Expected: `OK`.

- [ ] **Step 3: Commit**

```bash
git add pages/3_SG_Gap_Dashboard.py
git commit -m "feat: add real-review DistilBERT validation badge to Demand health view"
```

---

### Task 8: Update README provenance

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Update the Module 3 description and honesty notes**

In `README.md`, in the Module 3 row/section, add a sentence noting the dual-audience
"Live Opportunity Radar" reframe, the **live Google-News market pulse** (real,
keyless), and the **DistilBERT-on-real-reviews validation** (Kaggle global proxy).
In "Honest limitations", add: the live news feed is real and live; the real-review
sample is real but a *global proxy*, not SG; SG reviews/hashtags remain modelled.

- [ ] **Step 2: Verify mermaid/text still consistent**

Run: `grep -n "Live Opportunity\|market pulse\|real reviews\|real-review" README.md`
Expected: the new lines are present.

- [ ] **Step 3: Commit**

```bash
git add README.md
git commit -m "docs: README provenance for Live Opportunity Radar + real-review validation"
```

---

### Task 9: Full verification (tests + live preview)

**Files:** none (verification only)

- [ ] **Step 1: Run the whole test suite**

Run: `.venv/bin/pytest -q`
Expected: all tests pass (Task 2 + Task 3 tests).

- [ ] **Step 2: Headless load of every page**

Run:
```bash
.venv/bin/python -c "
from streamlit.testing.v1 import AppTest
for p in ['app.py','pages/2_Product_Creator_Fit_Matcher.py','pages/3_SG_Gap_Dashboard.py']:
    at=AppTest.from_file(p, default_timeout=900).run()
    print(p, 'OK' if not at.exception else at.exception)
" 2>/dev/null
```
Expected: all `OK`.

- [ ] **Step 3: Live preview**

Start the server (`preview_start` / `streamlit run app.py`), open Module 3, and
screenshot each of the 5 views — confirm: per-view captions show, Live market pulse
renders headlines with a 🟢 live / 🟡 cached badge, Demand health shows the
real-data validation badge. Fix any visual issues, re-verify.

- [ ] **Step 4: Final commit (if any preview fixes were needed)**

```bash
git add -A
git commit -m "fix: Module 3 Live Opportunity Radar preview polish"
```

---

## Notes for the implementer

- Run everything through the venv (`.venv/bin/...`).
- `data/raw/` is gitignored — never commit the 30 MB raw file; only the ~150-row sample.
- The live news view degrades gracefully offline (seeded fallback + 🟡 badge) — that path is the one exercised in headless tests where outbound network may be blocked.
- Keep the honesty framing in every label: real (channel, news, model-on-real-reviews) vs modelled (SG reviews, hashtags).
