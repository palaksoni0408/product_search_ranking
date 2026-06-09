"""Rule-based QueryUnderstanding implementation.

Pipeline order (§7.7):
  normalize → price_extract (strip) → brand_extract → category_extract
  → attribute_extract → assemble must_terms → build filters → QueryPlan

Each step is a pure extractor function; this class wires them together with
the loaded config data.
"""

from __future__ import annotations

import re
from pathlib import Path

from product_search.config import load_yaml
from product_search.query_understanding.base import QueryUnderstanding
from product_search.query_understanding.extractors import (
    extract_attributes,
    extract_brand,
    extract_category,
    extract_price,
    normalize_text,
)
from product_search.schemas import QueryFilters, QueryPlan

_INTERROGATIVES = re.compile(r"\b(how|what|why|when|where|which|who)\b", re.I)


class RuleBasedQueryUnderstanding(QueryUnderstanding):
    """Deterministic rule-based parser for shopping queries (§7)."""

    def __init__(
        self,
        taxonomy: dict,
        brand_list: list[str],
        attr_map: dict,
        unit_tokens: set[str],
    ) -> None:
        self._taxonomy = taxonomy
        self._brand_list = brand_list
        self._attr_map = attr_map
        self._unit_tokens = unit_tokens

    @classmethod
    def from_config(cls, config_dir: Path) -> "RuleBasedQueryUnderstanding":
        """Load taxonomy, brands, and attributes from config YAML files."""
        taxonomy = load_yaml(config_dir / "taxonomy.yaml").get("categories", {})
        brand_list: list[str] = load_yaml(config_dir / "brands.yaml").get("brands", [])
        attrs_cfg = load_yaml(config_dir / "attributes.yaml")
        attr_map: dict = attrs_cfg.get("attributes", {})
        unit_tokens: set[str] = set(attrs_cfg.get("unit_tokens", []))
        return cls(taxonomy, brand_list, attr_map, unit_tokens)

    # ── Public ────────────────────────────────────────────────────────────────

    def parse(self, raw: str) -> QueryPlan:
        """Convert raw query text into a structured QueryPlan."""
        if not raw or not raw.strip():
            return QueryPlan(raw=raw or "", clean_text="", intent="empty")

        # 1. Normalise (lowercase, NFKC, collapse whitespace)
        text = normalize_text(raw)

        # 2. Price: extract constraint and strip price phrase from text
        price_constraint, text = extract_price(text, self._unit_tokens)

        # 3. Attributes: run on price-stripped text BEFORE category strips tokens.
        #    e.g. "gaming" in "gaming mouse" must be captured before the surface
        #    form "gaming mouse" is stripped by category extraction.
        attributes = extract_attributes(text, self._attr_map)

        # 4. Brand: use raw input for the capitalization ambiguity guard
        brand, text = extract_brand(text, self._brand_list, raw_ref=raw)

        # 5. Category: longest-match against taxonomy surface forms
        category, cat_confidence, text = extract_category(text, self._taxonomy)

        # 6. Residual must_terms: non-trivial tokens left after above stripping
        must_terms = [t for t in text.split() if t and len(t) > 1]

        # 7. Intent detection
        intent = self._classify_intent(raw, brand, category, must_terms)

        # 8. Build hard filters from price constraint
        try:
            filters = QueryFilters(
                price_min=price_constraint.price_min,
                price_max=price_constraint.price_max,
                in_stock=True,
            )
        except Exception:
            # Conflicting prices (min > max) — log and drop both
            filters = QueryFilters(in_stock=True)

        # 9. Confidence scores
        confidence: dict[str, float] = {}
        if category:
            confidence["category"] = cat_confidence
        if price_constraint.price_min is not None or price_constraint.price_max is not None:
            confidence["price"] = 1.0

        return QueryPlan(
            raw=raw,
            clean_text=text.strip(),
            must_terms=must_terms,
            intent=intent,
            category=category,
            brand=brand,
            attributes=attributes,
            filters=filters,
            confidence=confidence,
        )

    # ── Private helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _classify_intent(
        raw: str,
        brand: str | None,
        category: str | None,
        must_terms: list[str],
    ) -> str:
        if not raw.strip():
            return "empty"
        if _INTERROGATIVES.search(raw):
            return "informational"
        if brand and not category and not must_terms:
            return "navigational"
        return "product_search"
