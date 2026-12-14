"""Environment configuration. Settings do not open files, networks, or model clients."""

from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RANK_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    environment: Literal["local", "test", "staging", "production"] = "local"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    cors_origins: list[str] = ["http://127.0.0.1:5173", "http://localhost:5173"]
    docs_enabled: bool = True

    engine: Literal["tfidf", "bm25", "hybrid", "elastic", "indexed"] = "hybrid"
    redis_url: str | None = None
    release: str = "v1"
    multi_interest_percent: int = Field(default=0, ge=0, le=100)
    adaptive_fusion: bool = False
    itemcf_percent: int = Field(default=0, ge=0, le=100)
    metrics_enabled: bool = False
    otlp_endpoint: str | None = None
    elastic_url: str = "http://127.0.0.1:9200"
    multilingual_dir: Path | None = None
    neural_dir: Path | None = None
    ranker_path: Path | None = None
    review_events: Path | None = None
    feedback_db: Path = Path("rank-feedback.sqlite3")
    feedback_model: Path | None = None
    tower_path: Path | None = None
    deep_probes: bool = False
    semantic_timeout_ms: int = Field(default=200, ge=1, le=10000)
    segment_root: Path | None = None
    vector_root: Path | None = None
    encoder_root: Path = Path("../data/raw")
    vector_recommendations: bool = False
    index_path: Path | None = None
    catalog_path: Path | None = None
    catalog_paths: list[Path] = []
    catalog_id: str = "unconfigured"

    @model_validator(mode="after")
    def check_buckets(self):
        if self.itemcf_percent + self.multi_interest_percent > 100:
            raise ValueError("Recommendation allocation exceeds 100 percent")
        return self
