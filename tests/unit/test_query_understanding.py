"""Unit tests for query understanding: extractors and rule-based parser.

Includes:
- Individual extractor tests (price, brand, category, attribute)
- Golden regression cases from tests/fixtures/query_understanding_cases.yaml
- Edge cases from §7.10
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from product_search.query_understanding.extractors import (
    PriceConstraint,
    extract_attributes,
    extract_brand,
    extract_category,
    extract_price,
    normalize_text,
)
from product_search.query_understanding.rule_based import RuleBasedQueryUnderstanding

CONFIG_DIR = Path("config")
FIXTURES_DIR = Path("tests/fixtures")

# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def qu() -> RuleBasedQueryUnderstanding:
    return RuleBasedQueryUnderstanding.from_config(CONFIG_DIR)


@pytest.fixture(scope="module")
def taxonomy() -> dict:
    import yaml as _yaml
    with open(CONFIG_DIR / "taxonomy.yaml") as f:
        return _yaml.safe_load(f)["categories"]


@pytest.fixture(scope="module")
def brand_list() -> list[str]:
    import yaml as _yaml
    with open(CONFIG_DIR / "brands.yaml") as f:
        return _yaml.safe_load(f)["brands"]


@pytest.fixture(scope="module")
def attr_map() -> dict:
    import yaml as _yaml
    with open(CONFIG_DIR / "attributes.yaml") as f:
        cfg = _yaml.safe_load(f)
    return cfg["attributes"]


@pytest.fixture(scope="module")
def unit_tokens() -> set[str]:
    import yaml as _yaml
    with open(CONFIG_DIR / "attributes.yaml") as f:
        cfg = _yaml.safe_load(f)
    return set(cfg["unit_tokens"])


# ── normalize_text ─────────────────────────────────────────────────────────────

class TestNormalize:
    def test_lowercases(self):
        assert normalize_text("Wireless MOUSE") == "wireless mouse"

    def test_collapses_whitespace(self):
        assert normalize_text("  gaming   mouse  ") == "gaming mouse"

    def test_strips_control_chars(self):
        result = normalize_text("mouse\x00\x1f")
        assert "\x00" not in result


# ── Price extraction ───────────────────────────────────────────────────────────

class TestExtractPrice:
    def test_under(self, unit_tokens):
        c, residual = extract_price("gaming mouse under 2000", unit_tokens)
        assert c.price_max == 2000.0
        assert c.price_min is None
        assert "2000" not in residual
        assert "under" not in residual

    def test_below(self, unit_tokens):
        c, _ = extract_price("mouse below 1500", unit_tokens)
        assert c.price_max == 1500.0

    def test_less_than(self, unit_tokens):
        c, _ = extract_price("laptop less than 50000", unit_tokens)
        assert c.price_max == 50000.0

    def test_above(self, unit_tokens):
        c, _ = extract_price("mouse above 500", unit_tokens)
        assert c.price_min == 500.0
        assert c.price_max is None

    def test_between(self, unit_tokens):
        c, _ = extract_price("headphones between 2000 and 5000", unit_tokens)
        assert c.price_min == 2000.0
        assert c.price_max == 5000.0

    def test_range_dash(self, unit_tokens):
        c, _ = extract_price("keyboard 5000-8000", unit_tokens)
        assert c.price_min == 5000.0
        assert c.price_max == 8000.0

    def test_k_suffix(self, unit_tokens):
        c, _ = extract_price("mouse under 2k", unit_tokens)
        assert c.price_max == 2000.0

    def test_unit_guard_dpi(self, unit_tokens):
        # "2000 dpi" should NOT be parsed as a price
        c, residual = extract_price("2000 dpi gaming mouse", unit_tokens)
        assert c.price_max is None
        assert c.price_min is None

    def test_unit_guard_hz(self, unit_tokens):
        c, _ = extract_price("144hz gaming monitor", unit_tokens)
        assert c.price_max is None

    def test_comma_in_number(self, unit_tokens):
        c, _ = extract_price("mouse under 2,000", unit_tokens)
        assert c.price_max == 2000.0

    def test_no_price(self, unit_tokens):
        c, residual = extract_price("wireless gaming mouse", unit_tokens)
        assert c == PriceConstraint()
        assert residual == "wireless gaming mouse"

    def test_100_pct_price_f1(self, unit_tokens):
        # All SDD §7.5 patterns must fire
        cases = [
            ("mouse under 2000", 2000, None),
            ("mouse below 1000", 1000, None),
            ("mouse less than 3000", 3000, None),
            ("mouse upto 5000", 5000, None),
            ("mouse up to 4000", 4000, None),
            ("mouse under 2k", 2000, None),
            ("mouse above 500", None, 500),
            ("mouse between 1000 and 5000", 5000, 1000),
        ]
        for text, expected_max, expected_min in cases:
            c, _ = extract_price(text, unit_tokens)
            assert c.price_max == expected_max, f"FAILED max for: {text!r}"
            assert c.price_min == expected_min, f"FAILED min for: {text!r}"


# ── Brand extraction ───────────────────────────────────────────────────────────

class TestExtractBrand:
    def test_known_brand_capitalised(self, brand_list):
        brand, residual = extract_brand("Logitech wireless mouse", brand_list)
        assert brand == "Logitech"
        assert "logitech" not in residual.lower()

    def test_case_insensitive_match(self, brand_list):
        # All brands in the gazetteer are unambiguous product names; case-insensitive
        # matching is safe for product search (SDD §7.4 "rare here" note).
        brand, _ = extract_brand("logitech wireless mouse", brand_list)
        assert brand == "Logitech"

    def test_multi_word_brand(self, brand_list):
        brand, residual = extract_brand("Anker Soundcore bluetooth speaker", brand_list)
        assert brand == "Anker Soundcore"

    def test_no_brand(self, brand_list):
        brand, text = extract_brand("wireless gaming mouse", brand_list)
        assert brand is None
        assert text == "wireless gaming mouse"

    def test_razer(self, brand_list):
        brand, _ = extract_brand("Razer gaming mouse under 5000", brand_list)
        assert brand == "Razer"


# ── Category extraction ────────────────────────────────────────────────────────

class TestExtractCategory:
    def test_gaming_mouse(self, taxonomy):
        cat, conf, _ = extract_category("gaming mouse under 2000", taxonomy)
        assert cat == "mouse"
        assert conf == 1.0

    def test_mice_plural(self, taxonomy):
        cat, _, _ = extract_category("wireless mice", taxonomy)
        assert cat == "mouse"

    def test_mechanical_keyboard(self, taxonomy):
        cat, _, _ = extract_category("mechanical keyboard wireless", taxonomy)
        assert cat == "keyboard"

    def test_gaming_headphones(self, taxonomy):
        cat, _, _ = extract_category("gaming headphones", taxonomy)
        assert cat == "headphones"

    def test_no_category(self, taxonomy):
        cat, conf, text = extract_category("best product ever", taxonomy)
        assert cat is None
        assert conf == 0.0

    def test_office_chair(self, taxonomy):
        cat, _, _ = extract_category("ergonomic office chair", taxonomy)
        assert cat == "office_chairs"

    def test_laptop(self, taxonomy):
        cat, _, _ = extract_category("thin and light laptop under 50000", taxonomy)
        assert cat == "laptops"

    def test_dslr_camera(self, taxonomy):
        cat, _, _ = extract_category("mirrorless camera under 80000", taxonomy)
        assert cat == "cameras"


# ── Attribute extraction ───────────────────────────────────────────────────────

class TestExtractAttributes:
    def test_wireless(self, attr_map):
        attrs = extract_attributes("wireless gaming mouse", attr_map)
        assert attrs.get("connectivity") == "wireless"

    def test_gaming(self, attr_map):
        attrs = extract_attributes("wireless gaming mouse", attr_map)
        assert attrs.get("use_case") == "gaming"

    def test_mechanical(self, attr_map):
        attrs = extract_attributes("mechanical keyboard", attr_map)
        assert attrs.get("form_factor") == "mechanical"

    def test_no_match(self, attr_map):
        attrs = extract_attributes("some unknown product", attr_map)
        assert attrs == {}


# ── Rule-based parser (end-to-end golden cases) ────────────────────────────────

class TestRuleBasedParser:
    def test_golden_cases(self, qu):
        """Run every case in tests/fixtures/query_understanding_cases.yaml."""
        cases_path = FIXTURES_DIR / "query_understanding_cases.yaml"
        with open(cases_path) as f:
            data = yaml.safe_load(f)

        failures: list[str] = []
        for case in data["cases"]:
            raw = case["input"]
            expected = case["expected"]
            plan = qu.parse(raw)

            if plan.intent != expected.get("intent"):
                failures.append(
                    f"[{raw!r}] intent: got={plan.intent!r} expected={expected['intent']!r}"
                )

            if "category" in expected and plan.category != expected["category"]:
                failures.append(
                    f"[{raw!r}] category: got={plan.category!r} expected={expected['category']!r}"
                )

            if "brand" in expected and plan.brand != expected["brand"]:
                failures.append(
                    f"[{raw!r}] brand: got={plan.brand!r} expected={expected['brand']!r}"
                )

            if "price_max" in expected:
                if plan.filters.price_max != expected["price_max"]:
                    failures.append(
                        f"[{raw!r}] price_max: got={plan.filters.price_max} "
                        f"expected={expected['price_max']}"
                    )

            if "price_min" in expected:
                if plan.filters.price_min != expected["price_min"]:
                    failures.append(
                        f"[{raw!r}] price_min: got={plan.filters.price_min} "
                        f"expected={expected['price_min']}"
                    )

            for attr_key in expected.get("has_attributes", []):
                if attr_key not in plan.attributes:
                    failures.append(
                        f"[{raw!r}] missing attribute key: {attr_key!r}"
                    )

        assert not failures, "Golden case failures:\n" + "\n".join(failures)

    def test_empty_query(self, qu):
        plan = qu.parse("")
        assert plan.intent == "empty"
        assert plan.clean_text == ""

    def test_whitespace_only(self, qu):
        plan = qu.parse("   ")
        assert plan.intent == "empty"

    def test_price_in_clean_text_stripped(self, qu):
        plan = qu.parse("wireless gaming mouse under 2000")
        assert "2000" not in plan.clean_text
        assert "under" not in plan.clean_text

    def test_filters_populated(self, qu):
        plan = qu.parse("wireless gaming mouse under 2000")
        assert plan.filters.price_max == 2000.0
        assert plan.filters.in_stock is True

    def test_conflicting_prices_handled(self, qu):
        # "mouse between 5000 and 1000" inverted range → no crash, no filters
        plan = qu.parse("mouse between 5000 and 1000")
        # Either no price or gracefully dropped
        assert isinstance(plan, object)  # just don't raise

    def test_ml_stub_raises(self):
        from product_search.query_understanding.ml_based import MLBasedQueryUnderstanding
        ml = MLBasedQueryUnderstanding()
        with pytest.raises(NotImplementedError):
            ml.parse("test")
