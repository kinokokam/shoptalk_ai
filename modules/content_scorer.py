"""Module 1 core logic: Product → Content Scorer.

Pipeline: product image --BLIP-2--> caption --Llama 3.2 (Ollama)--> 5 hook
candidates --rubric--> scored & ranked hooks.

Everything runs locally. Each model stage degrades gracefully:
- no image            -> skip captioning, use the text description alone
- Ollama unreachable  -> silent template fallback (generate_hooks reports the
                         source so the UI can label output, never warn)
"""

import hashlib
import json
import re

import requests
import streamlit as st

from modules.shared import OLLAMA_MODEL, OLLAMA_URL

# BLIP-2 (Salesforce/blip2-opt-2.7b) is the spec'd captioner; it runs on CPU but
# weighs ~15 GB on disk. blip-base (~1 GB) is offered as a fast-demo alternative.
CAPTION_MODELS = {
    "BLIP-2 OPT-2.7B (full pipeline, ~15 GB download)": "Salesforce/blip2-opt-2.7b",
    "BLIP base (fast demo, ~1 GB download)": "Salesforce/blip-image-captioning-base",
}


@st.cache_resource(show_spinner=False)
def _load_captioner(model_id: str):
    """Load a BLIP/BLIP-2 captioner directly (CPU).

    We load the model classes by hand rather than via pipeline("image-to-text"):
    transformers 5.x dropped that pipeline task. use_fast=False keeps the slow
    PIL-based image processor so torchvision isn't a required dependency.
    """
    import torch
    from transformers import AutoProcessor

    if "blip2" in model_id:
        from transformers import Blip2ForConditionalGeneration as CaptionModel
    else:
        from transformers import BlipForConditionalGeneration as CaptionModel

    processor = AutoProcessor.from_pretrained(model_id, use_fast=False)
    model = CaptionModel.from_pretrained(model_id, torch_dtype=torch.float32).to("cpu")
    return processor, model


def caption_image(image, model_id: str) -> str:
    """Caption a PIL image with the selected BLIP variant on CPU."""
    import torch

    processor, model = _load_captioner(model_id)
    inputs = processor(images=image, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=40)
    return processor.decode(out[0], skip_special_tokens=True).strip()


# ----------------------------------------------------------------- generation

_SYSTEM_PROMPT = (
    "You are a top-performing TikTok Shop Singapore content strategist. You write "
    "scroll-stopping first-3-second video hooks that make Singaporean viewers stop "
    "and watch. You know local context: HDB living, MRT commutes, humid weather, "
    "hawker culture, kiasu deal-hunting.\n\n"
    "Every great hook uses at least one of these four proven patterns:\n"
    "1. CONTRAST / CONTRADICTION — unresolved tension the brain can't scroll past "
    '("Looks cheap. Performs like luxury." / "Terrified? Yes. Worth it? 100%.").\n'
    "2. HYPER-SPECIFICITY — one weirdly specific person/moment, not a vague audience "
    '("For the girl reapplying sunscreen in the office toilet at 2pm...").\n'
    "3. TIMEFRAME TENSION — an unexpected, punchy timeframe "
    '("3 weeks of results in 30 seconds").\n'
    "4. POV AS ADVICE — advice disguised as a relatable scenario so defenses drop "
    '("POV: you finally fixed X without spending a fortune").\n\n'
    "Rules: keep each hook under 15 words, spoken-friendly, no hashtags, no emojis. "
    "Anchor every hook in the product's real details — never a generic template."
)

# Hook angles the UI can request. "Mix" returns one hook per pattern.
ANGLES = ["Mix", "Contrast", "Hyper-specific", "Timeframe", "POV"]

_ANGLE_GUIDANCE = {
    "Mix": "Use a different one of the four patterns for each hook so the set is varied.",
    "Contrast": "Lead every hook with contrast or contradiction — unresolved tension.",
    "Hyper-specific": "Make every hook hyper-specific to one person and one vivid moment.",
    "Timeframe": "Build every hook around an unexpected, punchy timeframe.",
    "POV": "Write every hook as a 'POV:' scenario that is really advice in disguise.",
}


def _llama_generate(prompt: str, system: str) -> str:
    """Stream a completion from the local quantised Llama model.

    Streaming matters on CPU: with stream=false no bytes arrive until the full
    generation finishes, so one slow run trips the HTTP read timeout. Streamed
    chunks reset the read clock token by token. keep_alive holds the model in
    memory so back-to-back demo runs skip the reload cost.
    """
    resp = requests.post(
        f"{OLLAMA_URL}/api/generate",
        json={
            "model": OLLAMA_MODEL,
            "prompt": prompt,
            "system": system,
            "stream": True,
            "keep_alive": "30m",
            "options": {"temperature": 0.8, "num_predict": 256},
        },
        stream=True,
        timeout=(5, 180),  # (connect, per-chunk read) — first chunk includes model load
    )
    resp.raise_for_status()
    parts = []
    for line in resp.iter_lines():
        if not line:
            continue
        chunk = json.loads(line)
        parts.append(chunk.get("response", ""))
        if chunk.get("done"):
            break
    return "".join(parts).strip()


def generate_hooks_llm(product_name: str, description: str, caption: str | None,
                       n: int = 5, category: str | None = None,
                       angle: str = "Mix") -> list[str]:
    """Ask the local quantised Llama model for n hook candidates."""
    visual = f'\nWhat the product looks like (image caption): "{caption}"' if caption else ""
    cat_line = f"\nCategory: {category}" if category else ""
    guidance = _ANGLE_GUIDANCE.get(angle, _ANGLE_GUIDANCE["Mix"])
    prompt = (
        f'Product: "{product_name}"{cat_line}\n'
        f'Description: "{description}"{visual}\n\n'
        f"Write exactly {n} different TikTok video hooks for selling THIS specific product "
        f"to Singapore viewers. {guidance} Ground every hook in the product's actual details "
        f"above — name a concrete benefit, use-case or feature, never a generic template. "
        f"Return them as a numbered list, one hook per line, nothing else."
    )
    raw = _llama_generate(prompt, system=_SYSTEM_PROMPT)
    hooks = [re.sub(r"^\s*\d+[\.\)]\s*", "", line).strip().strip('"')
             for line in raw.splitlines() if re.match(r"^\s*\d+[\.\)]", line)]
    return hooks[:n] if hooks else [raw.strip()[:120]]


def generate_hooks(product_name: str, description: str, caption: str | None,
                   n: int = 5, category: str | None = None,
                   angle: str = "Mix") -> tuple[list[str], str]:
    """Llama 3 by default; product-tailored template fallback if Ollama is unreachable.

    Returns (hooks, source) where source is "llama3" or "template" so the UI can
    label the output honestly (and tell the user how to switch on the local LLM).
    """
    try:
        return generate_hooks_llm(product_name, description, caption, n, category, angle), "llama3"
    except (requests.RequestException, json.JSONDecodeError, KeyError):
        return generate_hooks_fallback(product_name, description, n, category, angle), "template"


# Words too generic to anchor a hook on — stripped before picking a "benefit".
_DESC_STOP = {
    "the", "a", "an", "and", "or", "for", "with", "your", "you", "that", "this",
    "from", "of", "to", "in", "on", "is", "it", "its", "are", "be", "as", "at",
    "by", "my", "our", "use", "using", "used", "made", "design", "designed",
    "perfect", "great", "best", "quality", "premium", "new", "product", "item",
    "set", "pack", "more", "less", "very", "super", "ultra", "easy", "simple",
}


def _benefits(description: str) -> list[str]:
    """Pull the salient content words from a description, in order, deduped."""
    words = re.findall(r"[a-zA-Z][a-zA-Z\-]{3,}", (description or "").lower())
    out: list[str] = []
    for w in words:
        if w in _DESC_STOP or w in out:
            continue
        out.append(w)
    return out


def _angle_pools(short: str, benefit: str, feature: str, cat: str) -> dict[str, list[str]]:
    """Tailored hook templates grouped by the four proven hook patterns."""
    return {
        "Contrast": [
            f"Everyone says {benefit} is impossible at home. The {short} disagrees.",
            f"Looks basic. The {short} performs nothing like it looks.",
            f"Cheap? Yes. Feels premium? Also yes. The {short} makes no sense.",
            f"I wanted to hate the {short}. Now I can't stop using it.",
        ],
        "Hyper-specific": [
            f"If you've ever sweated through your shirt on the MRT before 9am — the {short}",
            f"For the one re-applying sunscreen in the office toilet at 2pm: the {short}",
            f"Your HDB kitchen is the size of a toilet and the {short} still fits",
            f"That auntie at the void deck was right about the {short}",
        ],
        "Timeframe": [
            f"3 weeks of {benefit} sorted by one {cat} buy: the {short}",
            f"From 'ugh' to done in 30 seconds — the {short}",
            f"I gave the {short} 7 days. Day 3 changed my mind.",
            f"60 seconds with the {short} vs my old routine. Not close.",
        ],
        "POV": [
            f"POV: you finally figured out {benefit} without spending a fortune — {short}",
            f"POV: you don't feel like dealing with {benefit}, so the {short} does it",
            f"POV: you found the {short} before your group chat did",
            f"POV: it's payday and the {short} is still sitting in your cart",
        ],
        "SocialProof": [
            f"This {short} keeps selling out on TikTok Shop SG — here's why",
            f"My whole group chat bought the {short} after one video",
            f"The {short} quietly taking over SG For You pages",
            f"Don't buy another {cat} buy until you've seen this {feature} test",
        ],
    }


def generate_hooks_fallback(product_name: str, description: str, n: int = 5,
                            category: str | None = None, angle: str = "Mix") -> list[str]:
    """Product-tailored hooks used when Ollama is offline.

    Weaves the product's own benefit/feature words and category into templates
    built on the four proven hook patterns. For "Mix" it returns one hook per
    pattern; for a specific angle it draws from that pattern's pool. A hash of
    the product rotates the picks so different products get different hooks while
    the same product stays stable run-to-run.
    """
    short = product_name.split(",")[0].strip() or "this find"
    kws = _benefits(description)
    benefit = kws[0] if kws else (category.lower() if category else "this")
    feature = kws[1] if len(kws) > 1 else benefit
    cat = (category or "everyday").lower()

    pools = _angle_pools(short, benefit, feature, cat)
    seed = int(hashlib.md5(f"{short}|{description}".encode()).hexdigest(), 16)

    def _rotate(items: list[str]) -> list[str]:
        s = seed % len(items)
        return items[s:] + items[:s]

    if angle in pools:                       # one chosen pattern → draw from its pool
        ordered = _rotate(pools[angle]) + [h for k, v in pools.items()
                                           if k != angle for h in _rotate(v)]
    else:                                     # "Mix" → one hook from each pattern, rotated
        order = _rotate(list(pools.keys()))
        ordered = [_rotate(pools[k])[0] for k in order]
        ordered += [h for k in order for h in _rotate(pools[k])[1:]]

    seen, out = set(), []
    for hk in ordered:
        if hk not in seen:
            seen.add(hk)
            out.append(hk)
        if len(out) >= n:
            break
    return out


# -------------------------------------------------------------------- scoring

# Transparent rubric mapped to the proven hook patterns, each observable in the
# hook text itself — so a seller sees *why* a hook scores, not a black-box number.
_CONTRAST = ["but ", "?", " vs ", "actually", "turns out", "anything but", "no sense",
             "disagrees", "nothing like", "wanted to hate", "not really", "absolutely",
             "still ", " yet", "until ", "before your"]
_POV = ["pov", "if you've ever", "for the one", "for anyone", "that one", "you don't feel like"]
_SG_LOCAL = ["sg", "singapore", "hdb", "bto", "mrt", "hawker", "aircon", "humid", "shiok",
             "kiasu", "ez-link", "tampines", "jurong", "punggol", "void deck", "auntie",
             "group chat", "for you page", "fyp", "bubble tea", "payday"]
_NUMBER_PATTERN = re.compile(r"\d")
_TIME_PATTERN = re.compile(
    r"\b\d+\s*(?:second|sec|minute|min|hour|hr|day|week|month|year)s?\b"
    r"|overnight|tonight|\b\d{1,2}\s*(?:am|pm)\b|in seconds",
    re.I,
)


def score_hook(hook: str) -> dict:
    """Score one hook 0-100 across 5 explainable dimensions built on the proven
    hook patterns: contrast/tension, hyper-specificity, timeframe, SG fit, brevity.

    Graduated, not binary: each dimension scales with how many real signals the
    hook carries, so stronger hooks pull clear instead of flat-lining at 100.
    """
    h = hook.lower()
    words = len(hook.split())

    contrast_hits = sum(1 for k in _CONTRAST if k in h)
    pov_hit = any(k in h for k in _POV)
    sg = sum(1 for k in _SG_LOCAL if k in h)
    has_num = bool(_NUMBER_PATTERN.search(hook))
    has_time = bool(_TIME_PATTERN.search(hook))
    proper_noun = any(c.isupper() for c in hook[1:])  # a named product/brand = specific

    contrast = min(22, contrast_hits * 9 + (7 if pov_hit else 0))
    specificity = min(22, (9 if has_num else 0) + (6 if proper_noun else 0)
                      + (7 if len(hook) >= 45 else 0))
    timeframe = min(18, 18 if has_time else (6 if has_num else 0))
    sg_relevance = min(16, sg * 10)                     # 0 / 10 / 16
    # Sweet spot for a spoken 3-second hook is ~6-12 words; long hooks get docked.
    if 6 <= words <= 12:
        brevity = 18
    elif words <= 15:
        brevity = 13
    elif words <= 19:
        brevity = 8
    else:
        brevity = 3

    # Cap below 100: even a strong hook should read as room-to-improve, and it
    # keeps the leaderboard honest when the LLM writes several good candidates.
    total = min(96, contrast + specificity + timeframe + sg_relevance + brevity)
    return {
        "hook": hook,
        "contrast": contrast,
        "specificity": specificity,
        "timeframe": timeframe,
        "sg_relevance": sg_relevance,
        "brevity": brevity,
        "total": total,
    }


def score_hooks(hooks: list[str]) -> list[dict]:
    return sorted((score_hook(h) for h in hooks), key=lambda d: d["total"], reverse=True)
