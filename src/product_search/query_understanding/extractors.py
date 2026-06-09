"""Pure extractor functions for query understanding.

Each function is a pure transformation: (text, config) → (result, residual_text).
No I/O, no globals, fully unit-testable.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field


# ── Normalisation ─────────────────────────────────────────────────────────────

def normalize_text(text: str) -> str:
    """NFKC normalise, strip leading/trailing whitespace, collapse internal runs."""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"[\x00-\x1f\x7f]", "", text)   # remove control chars
    text = re.sub(r"\s+", " ", text).strip()
    return text.lower()


# ── Price extraction ──────────────────────────────────────────────────────────

@dataclass
class PriceConstraint:
    price_min: float | None = None
    price_max: float | None = None


def _parse_number(s: str) -> float:
    """Strip commas, currency symbols, and parse to float."""
    s = re.sub(r"[,₹$€£]", "", s).strip()
    return float(s)


def _followed_by_unit(text: str, match_end: int, unit_tokens: set[str]) -> bool:
    """Return True if the token immediately after match_end is a unit."""
    rest = text[match_end:].lstrip()
    m = re.match(r"[a-z]+", rest, re.I)
    return m is not None and m.group().lower() in unit_tokens


# Ordered price patterns.  Each tuple: (compiled regex, kind)
# kind: 'max', 'min', 'range', 'max_k'  (k = ×1000)
_PRICE_PATTERNS: list[tuple[re.Pattern, str]] = [
    # "under 2k", "below 2k"
    (re.compile(
        r"(?:under|below|less\s+than|upto|up\s+to)\s+(?:rs\.?\s*|₹\s*)?(\d[\d,]*)k\b",
        re.I,
    ), "max_k"),
    # "under 2000", "below 500", "less than 1000", "upto 3000"
    (re.compile(
        r"(?:under|below|less\s+than|upto|up\s+to)\s+(?:rs\.?\s*|₹\s*)?(\d[\d,]*)\b",
        re.I,
    ), "max"),
    # "over 1000", "above 500", "more than 2000"
    (re.compile(
        r"(?:over|above|more\s+than)\s+(?:rs\.?\s*|₹\s*)?(\d[\d,]*)\b",
        re.I,
    ), "min"),
    # "between 1000 and 3000"
    (re.compile(
        r"between\s+(?:rs\.?\s*|₹\s*)?(\d[\d,]*)\s+and\s+(?:rs\.?\s*|₹\s*)?(\d[\d,]*)\b",
        re.I,
    ), "range"),
    # "1000-3000" (digit range — require ≥3 digits to avoid DPI-style "800-1200dpi")
    (re.compile(r"\b(\d{3,})\s*[-–]\s*(\d{3,})\b"), "range"),
]


def extract_price(
    text: str,
    unit_tokens: set[str],
) -> tuple[PriceConstraint, str]:
    """Extract the first matching price expression; return constraint + residual text.

    Unit guard: if the matched number is immediately followed by a unit token
    (dpi, hz, gb, …) it is NOT treated as a price.
    """
    for pattern, kind in _PRICE_PATTERNS:
        m = pattern.search(text)
        if m is None:
            continue

        # Unit guard: check the last capturing group's end position
        last_end = m.end(m.lastindex) if m.lastindex else m.end()
        if _followed_by_unit(text, last_end, unit_tokens):
            continue

        # Parse
        if kind == "max":
            constraint = PriceConstraint(price_max=_parse_number(m.group(1)))
        elif kind == "max_k":
            constraint = PriceConstraint(price_max=_parse_number(m.group(1)) * 1000)
        elif kind == "min":
            constraint = PriceConstraint(price_min=_parse_number(m.group(1)))
        else:  # range
            lo = _parse_number(m.group(1))
            hi = _parse_number(m.group(2))
            if lo <= hi:
                constraint = PriceConstraint(price_min=lo, price_max=hi)
            else:
                # Inverted range → ignore both to avoid downstream error
                continue

        residual = (text[: m.start()] + text[m.end() :]).strip()
        residual = re.sub(r"\s+", " ", residual)
        return constraint, residual

    return PriceConstraint(), text


# ── Brand extraction ──────────────────────────────────────────────────────────

def extract_brand(
    text: str,
    brand_list: list[str],
    raw_ref: str | None = None,
) -> tuple[str | None, str]:
    """Match the longest brand name in text (case-insensitive, whole-word).

    raw_ref: original (pre-normalized) query string used for the capitalization
    ambiguity guard.  If None, falls back to checking text itself.

    Returns (canonical_brand_name, residual_text).
    """
    # Longest match first to prefer "Anker Soundcore" over "Anker"
    sorted_brands = sorted(brand_list, key=lambda b: len(b.split()), reverse=True)
    text_lower = text.lower()
    ref = raw_ref or text   # check capitalization against raw user input

    for brand in sorted_brands:
        brand_lower = brand.lower()
        pat = re.compile(r"\b" + re.escape(brand_lower) + r"\b", re.I)
        m = pat.search(text_lower)
        if m is None:
            continue

        residual = (text[: m.start()] + text[m.end() :]).strip()
        residual = re.sub(r"\s+", " ", residual)
        return brand, residual

    return None, text


# ── Category extraction ───────────────────────────────────────────────────────

def extract_category(
    text: str,
    taxonomy: dict,
) -> tuple[str | None, float, str]:
    """Longest-match scan over taxonomy surface forms.

    Returns (category_key, confidence, residual_text).
    Confidence is 1.0 for an exact surface-form match.
    """
    # Build (surface_lower, cat_key, token_count) list, longest-first
    candidates: list[tuple[str, str, int]] = []
    for cat_key, cat_info in taxonomy.items():
        for surface in cat_info.get("surface_forms", []):
            candidates.append((surface.lower(), cat_key, len(surface.split())))

    candidates.sort(key=lambda x: x[2], reverse=True)

    text_lower = text.lower()
    for surface_lower, cat_key, _ in candidates:
        pat = re.compile(r"\b" + re.escape(surface_lower) + r"\b", re.I)
        m = pat.search(text_lower)
        if m is None:
            continue

        residual = (text[: m.start()] + text[m.end() :]).strip()
        residual = re.sub(r"\s+", " ", residual)
        return cat_key, 1.0, residual

    return None, 0.0, text


# ── Attribute extraction ──────────────────────────────────────────────────────

def extract_attributes(
    text: str,
    attr_map: dict,
) -> dict[str, str]:
    """Match attribute surface forms in text; return {attr_key: matched_surface}.

    Does NOT strip matched tokens from text — attributes remain in must_terms
    so BM25 still scores on them.
    """
    text_lower = text.lower()
    found: dict[str, str] = {}

    for attr_key, attr_info in attr_map.items():
        for surface in attr_info.get("surface_forms", []):
            pat = re.compile(r"\b" + re.escape(surface.lower()) + r"\b", re.I)
            if pat.search(text_lower):
                found[attr_key] = surface
                break  # first match per attribute key

    return found
