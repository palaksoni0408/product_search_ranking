"""Load and validate application configuration.

Reads config/config.yaml and merges environment variable overrides.
Use get_settings() everywhere; it is cached after first load.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from product_search.api.errors import ConfigError


class ESConfig(BaseModel):
    host: str = "http://localhost:9200"
    index: str = "products"
    username: str | None = None
    password: str | None = None


class PathsConfig(BaseModel):
    models_dir: Path = Path("models")
    feature_store_dir: Path = Path("feature_store")
    data_dir: Path = Path("data")


class LTRModelConfig(BaseModel):
    version: str = "v1"


class CrossEncoderModelConfig(BaseModel):
    version: str = "v1"
    base_model_id: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class ModelsConfig(BaseModel):
    ltr: LTRModelConfig = LTRModelConfig()
    cross_encoder: CrossEncoderModelConfig = CrossEncoderModelConfig()


class ServingConfig(BaseModel):
    retrieve_k: int = 100
    rerank_top_m: int = 20
    blend_alpha: float = 0.5
    enable_rerank: bool = True
    request_timeout_ms: int = 1000

    @field_validator("blend_alpha")
    @classmethod
    def alpha_in_range(cls, v: float) -> float:
        if not 0.0 <= v <= 1.0:
            raise ValueError("blend_alpha must be in [0, 1]")
        return v


class Settings(BaseSettings):
    """Master application settings loaded from config.yaml + env overrides."""

    model_config = SettingsConfigDict(
        env_nested_delimiter="__",
        extra="ignore",
    )

    es: ESConfig = ESConfig()
    paths: PathsConfig = PathsConfig()
    models: ModelsConfig = ModelsConfig()
    serving: ServingConfig = ServingConfig()
    rate_limit_per_min: int = 60
    log_level: str = "INFO"
    feature_schema_version: int = 1
    seed: int = 42


_CONFIG_PATH_ENV = "CONFIG_PATH"
_DEFAULT_CONFIG = Path("config/config.yaml")

_ENV_ALIASES = {
    "ES_HOST": ("es", "host"),
    "ES_INDEX": ("es", "index"),
    "ES_USERNAME": ("es", "username"),
    "ES_PASSWORD": ("es", "password"),
    "MODELS_DIR": ("paths", "models_dir"),
    "FEATURE_STORE_DIR": ("paths", "feature_store_dir"),
    "DATA_DIR": ("paths", "data_dir"),
    "LOG_LEVEL": ("log_level",),
    "ENABLE_RERANK": ("serving", "enable_rerank"),
}


def load_yaml(path: Path) -> dict[str, Any]:
    """Read a YAML file and return its contents as a dict."""
    with open(path) as f:
        return yaml.safe_load(f) or {}


def _apply_env_aliases(data: dict[str, Any]) -> dict[str, Any]:
    """Apply Compose-friendly environment variable aliases to config data."""
    merged = dict(data)
    for env_name, path in _ENV_ALIASES.items():
        value = os.environ.get(env_name)
        if value is None:
            continue

        target = merged
        for key in path[:-1]:
            current = target.get(key)
            if not isinstance(current, dict):
                current = {}
                target[key] = current
            target = current
        target[path[-1]] = value
    return merged


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return (cached) application settings, merging YAML file with env overrides."""
    config_path = Path(os.environ.get(_CONFIG_PATH_ENV, str(_DEFAULT_CONFIG)))
    try:
        if config_path.exists():
            data = _apply_env_aliases(load_yaml(config_path))
            return Settings.model_validate(data)
        return Settings.model_validate(_apply_env_aliases({}))
    except Exception as exc:
        raise ConfigError(f"Failed to load config from {config_path}: {exc}") from exc
