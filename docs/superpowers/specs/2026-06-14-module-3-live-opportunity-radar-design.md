# Module 3 v2 — "Live Opportunity Radar" design

**Date:** 2026-06-14
**Status:** Approved (brainstorm) → pending spec review
**Scope:** Reframe and extend the existing SG Gap Dashboard (`pages/3_SG_Gap_Dashboard.py`).

## 1. Goal

Turn Module 3 from a static analyst dashboard into an **interactive, partly-live
"Opportunity Radar"** that serves two audiences at once, with plain-language
descriptions on every view, a genuinely live market-news pulse, and a proof that
the sentiment model works on *real* review text — all without misrepresenting
what is real vs modelled.

## 2. Audiences

Module 3 is explicitly **dual-audience**:

- **TikTok Shop internal / seller-ops teams** — prioritisation: which categories
  to push creator incentives and seller onboarding toward.
- **Creators & beginners** — discovery: which categories have hungry buyers but
  little content, i.e. where a new video earns the most attention.

Every view carries a one-line *"what this tells you · who it's for"* caption so a
non-analyst understands it instantly.

## 3. Honesty spine (non-negotiable)

This is an interview app for TikTok; claims must survive scrutiny.

- **Real:** channel-revenue benchmark (Kaggle, static snapshot), the **live news
  feed** (Google News RSS), and the **DistilBERT-on-real-reviews validation**.
- **Modelled / mock:** SG reviews and hashtag/per-capita supply (live TikTok
  endpoints are blocked — stated plainly, "scrape-ready").
- **No TikTok scraping** (ToS + reputational risk + fragility) — explicitly rejected.

## 4. The five views (with in-UI descriptions)

Rendered via the existing `st.segmented_control`; the selected view shows its
description caption above the chart.

1. **Opportunity ranking** — *"Hungry buyers, thin content — the categories to act
   on first."* (teams + creators)
2. **Content supply vs ID/TH** — *"How far SG creator video lags Indonesia &
   Thailand, by category."* (teams)
3. **Demand health** — *"Are buyers actually happy? DistilBERT sentiment per
   category."* (teams + creators) — **adds the real-review validation badge.**
4. **Real channel benchmark** — *"Real sales proof TikTok Shop is the #2,
   under-tapped channel."* (teams)
5. **🆕 Live market pulse** — *"Live TikTok-Shop-SEA headlines, refreshed now."*
   (everyone)

## 5. New component: Live market pulse

**Module:** `modules/live_news.py` (new, pure-Python, testable).

- **Source:** Google News RSS search, keyless:
  `https://news.google.com/rss/search?q=<query>&hl=en-SG&gl=SG&ceid=SG:en`
  Query: `"TikTok Shop" (Singapore OR Southeast Asia)`.
- **Fetch & parse:** `requests.get` with a short timeout; parse XML with stdlib
  `xml.etree.ElementTree` (no new dependency). Extract per `<item>`: title, link,
  source, pubDate. Return a list of dicts, newest first, capped at ~8.
- **Caching:** `@st.cache_data(ttl=900)` (15 min) — "live" without hammering the feed.
- **Display:** headline (links out), source + relative time, and an *"as of
  HH:MM"* stamp using `datetime.now()`.
- **Offline / failure fallback:** on any timeout/parse error, return a small
  committed seed list of representative headlines and show an honest note
  ("couldn't reach the live feed — showing recent cached items"). The demo never
  renders blank.
- **Function shape:** `fetch_market_news(query: str, limit: int = 8) -> tuple[list[dict], bool]`
  returning `(items, is_live)` so the UI can label live vs fallback.

## 6. New component: real-review sentiment validation

**Goal:** prove DistilBERT works on real review text (not just the SG mock),
framed honestly as a *global proxy*, not SG demand.

- **Source:** Kaggle `mansithummar67/171k-product-review-with-sentiment-dataset`
  (real reviews; columns ProductName, ProductPrice, Rate, Review, Summary,
  Sentiment; ~84% positive; Indian marketplace). Pulled via Kaggle MCP into the
  gitignored `data/raw/`.
- **Adapter:** `data/adapt_real_reviews.py` reads the raw file and writes a small,
  **balanced committed sample** `data/real_reviews_sample.csv` (target ~150 rows,
  drawn across pos/neg/neutral) with columns: `product_name, review_text, rate,
  label`. Committed so the app runs without re-downloading (same pattern as
  `adapt_kaggle.py`).
- **Validation logic** (in `modules/gap_dashboard.py`): score the sample with the
  existing DistilBERT pipeline, compare predicted polarity to the provided
  `label`, compute **agreement %**. DistilBERT SST-2 is **binary** (positive/
  negative), while the dataset has pos/neg/**neutral** — so the agreement metric
  is computed on the **pos/neg rows only** (neutral rows excluded from the score,
  and that exclusion is stated in the UI caption). Cache with `@st.cache_data`.
  Cap sample size (~150, target balanced across classes) to bound CPU cost on an
  8 GB machine.
- **UI (Demand health view):** a small badge —
  *"DistilBERT validated on N real product reviews (Kaggle, global proxy) → X%
  agreement with human labels"* — plus an optional expander showing a few real
  reviews with the model's verdict.

## 7. Files touched

- **New:** `modules/live_news.py`, `data/adapt_real_reviews.py`,
  `data/real_reviews_sample.csv` (committed sample), spec doc (this file).
- **Modified:** `pages/3_SG_Gap_Dashboard.py` (reframed title/intro for both
  audiences, per-view description captions, new "Live market pulse" view, the
  validation badge in Demand health), `modules/gap_dashboard.py` (validation
  function), `modules/shared.py` (loader for the real-review sample if needed),
  `README.md` (provenance: add live news + real-review validation; keep honesty
  table accurate).
- **`.gitignore`:** ensure `data/raw/` stays ignored (already is).

## 8. Data flow

```
Kaggle MCP ──one-time──> data/raw/sentiment.csv ──adapt_real_reviews.py──> data/real_reviews_sample.csv (committed)
                                                                                   │
pages/3 ─ load mock reviews ─ DistilBERT ─ category opportunity ──────────────┐    │
        ─ load channel_revenue (real) ─ benchmark view                        │    │
        ─ real_reviews_sample ─ DistilBERT ─ agreement % (Demand health badge)┘◄───┘
        ─ live_news.fetch_market_news() ─ RSS (cached 15m) ─ Live market pulse view
```

## 9. Error handling

- **News feed:** timeout/parse failure → seeded fallback + honest note; never blank.
- **No internet at all:** same fallback path; the rest of the page is fully offline.
- **DistilBERT validation:** if the sample is missing, the badge is hidden (page
  still works); sample size capped to avoid long CPU stalls.

## 10. Testing

- `modules/live_news.py`: unit-test the XML parser against a **static RSS fixture**
  (no network in tests); test the fallback path when fetch raises.
- `modules/gap_dashboard.py`: test the agreement calculation on a tiny labelled
  fixture (mock the classifier) so it's deterministic and fast.
- Headless `AppTest` on `pages/3` loads with no exception (network mocked/failing
  → fallback path exercised).

## 11. Out of scope (YAGNI)

- TikTok scraping / any unofficial TikTok API.
- Replacing the SG mock reviews wholesale with dataset 1 (keeps the SG thesis clean).
- Google Trends demand signal (possible future; rate-limit risk).
- Any paid API or API key.
- Auto-refresh/websockets — the 15-min cache + manual rerun is sufficient.
