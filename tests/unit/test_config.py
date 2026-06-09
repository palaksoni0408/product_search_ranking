"""Unit tests for config.py — settings loading, YAML override, env override."""

from __future__ import annotations

from pathlib import Path

import pytest

from product_search.config import Settings, get_settings, load_yaml
from product_search.api.errors import ConfigError


class TestLoadYaml:
    def test_loads_valid_yaml(self, tmp_path):
        f = tmp_path / "cfg.yaml"
        f.write_text("es:\n  index: my_index\n")
        data = load_yaml(f)
        assert data["es"]["index"] == "my_index"

    def test_returns_empty_dict_for_blank_file(self, tmp_path):
        f = tmp_path / "blank.yaml"
        f.write_text("")
        assert load_yaml(f) == {}


class TestDefaultSettings:
    def test_defaults_are_sane(self):
        s = get_settings()
        assert s.es.index == "products"
        assert s.es.host == "http://localhost:9200"
        assert s.feature_schema_version == 1
        assert s.serving.retrieve_k == 100
        assert s.serving.rerank_top_m == 20
        assert 0.0 <= s.serving.blend_alpha <= 1.0

    def test_returns_same_instance_on_second_call(self):
        a = get_settings()
        b = get_settings()
        assert a is b


class TestYamlOverride:
    def test_yaml_overrides_defaults(self, tmp_path, monkeypatch):
        cfg = tmp_path / "config.yaml"
        cfg.write_text("es:\n  index: test_products\nfeature_schema_version: 2\n")
        monkeypatch.setenv("CONFIG_PATH", str(cfg))
        s = get_settings()
        assert s.es.index == "test_products"
        assert s.feature_schema_version == 2

    def test_missing_config_file_uses_defaults(self, tmp_path, monkeypatch):
        monkeypatch.setenv("CONFIG_PATH", str(tmp_path / "nonexistent.yaml"))
        s = get_settings()
        assert s.es.index == "products"


class TestValidation:
    def test_blend_alpha_out_of_range(self):
        with pytest.raises(Exception):
            Settings.model_validate({"serving": {"blend_alpha": 1.5}})

    def test_blend_alpha_boundary_values(self):
        s0 = Settings.model_validate({"serving": {"blend_alpha": 0.0}})
        assert s0.serving.blend_alpha == 0.0
        s1 = Settings.model_validate({"serving": {"blend_alpha": 1.0}})
        assert s1.serving.blend_alpha == 1.0
