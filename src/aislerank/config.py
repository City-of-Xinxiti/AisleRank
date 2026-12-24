"""Environment configuration. Settings do not open files, networks, or model clients."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Experiment(BaseModel):
    id: str = Field(min_length=1)
    layer: str = Field(min_length=1)
    variants: dict[str, int]
    whitelist: dict[str, str] = {}
    start: int = 0
    end: int = 253402300799
    enabled: bool = True


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RANK_",
        env_ignore_empty=True,
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    environment: Literal["local", "test", "staging", "production"] = "local"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    cors_origins: list[str] = ["http://127.0.0.1:5173", "http://localhost:5173"]
    docs_enabled: bool = True

    experiments: list[Experiment] = []
    engine: Literal["tfidf", "bm25", "hybrid", "elastic", "indexed"] = "hybrid"
    postgres_dsn: str | None = Field(default=None, repr=False)
    account_secret: str | None = Field(default=None, min_length=32, repr=False)
    ad_mode: Literal["off", "fixed", "auction"] = "off"
    pilot_secret: str | None = Field(default=None, repr=False)
    gateway_secret: str | None = Field(default=None, repr=False)
    event_origin: Literal["live", "synthetic"] = "live"
    feast_url: str | None = None
    triton_url: str | None = None
    triton_digest: str | None = Field(default=None, pattern="^[a-f0-9]{12}$")
    elastic_candidates: bool = False
    redis_url: str | None = None
    release: str = "v1"
    multi_interest_percent: int = Field(default=0, ge=0, le=100)
    candidate_policy: Literal["legacy", "equal", "rrf", "rules", "learned"] = "legacy"
    candidate_budget: int = Field(default=300, ge=1)
    channel_weights: dict[str, float] = {}
    matching_root: Path | None = None
    matching_modes: list[Literal["splade", "colbert"]] = ["splade", "colbert"]
    graph_rec_path: Path | None = None
    dwell_weight: float = Field(default=0, ge=0, le=1)
    revenue_weight: float = Field(default=0, ge=0, le=1)
    replica_root: Path | None = None
    replica_number: int = Field(default=0, ge=0)
    query_rules: Path | None = None
    recommendation_shadow: bool = False
    realtime_profile: bool = False
    explore: Literal["off", "ucb", "thompson"] = "off"
    multitask_path: Path | None = None
    generative_path: Path | None = None
    ad_pricing: Literal["legacy", "gsp", "vcg"] = "legacy"
    reserve_ecpm: int = Field(default=1, ge=1)
    ad_holdout: int = Field(default=0, ge=0, le=100)
    graph_enabled: bool = False
    mmr_strength: float = Field(default=0, ge=0, le=1)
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
    preload_index: bool = False
    vector_recommendations: bool = False
    index_path: Path | None = None
    catalog_path: Path | None = None
    catalog_paths: list[Path] = []
    catalog_id: str = "unconfigured"

    @model_validator(mode="after")
    def check_buckets(self):
        if (
            self.environment in {"staging", "production"}
            and self.postgres_dsn
            and not self.gateway_secret
        ):
            raise ValueError("Shared feedback requires gateway signing")
        if self.gateway_secret and (not self.postgres_dsn or len(self.gateway_secret) < 32):
            raise ValueError("Signed requests require a shared store and 32-byte secret")
        if len({e.id for e in self.experiments}) != len(self.experiments):
            raise ValueError("Duplicate experiment")
        for e in self.experiments:
            if (
                e.start >= e.end
                or not e.variants
                or min(e.variants.values()) < 0
                or not set(e.whitelist.values()) <= e.variants.keys()
            ):
                raise ValueError("Invalid experiment")
            if e.layer == "search" and not e.variants.keys() <= {"base", "candidate"}:
                raise ValueError("Unknown search variant")
            if e.layer == "recommendation" and not e.variants.keys() <= {
                "hybrid",
                "itemcf",
                "multi_interest",
            }:
                raise ValueError("Unknown recommendation strategy")
            if not e.enabled:
                continue
            group = [
                other
                for other in self.experiments
                if other.enabled and other.layer == e.layer and other.start <= e.start < other.end
            ]
            if sum(sum(other.variants.values()) for other in group) > 100 or sum(
                len(other.whitelist) for other in group
            ) != len({k for other in group for k in other.whitelist}):
                raise ValueError("Experiment conflict")
        if self.matching_root and (self.engine != "indexed" or not self.matching_modes):
            raise ValueError("Matching requires indexed retrieval and at least one channel")
        if self.replica_root and self.engine != "indexed":
            raise ValueError("Replica switching uses the indexed engine")
        if self.account_secret and (
            not self.gateway_secret
            or self.account_secret in {self.gateway_secret, self.pilot_secret}
        ):
            raise ValueError("Accounts require signed gateway and separate account key")
        if self.ad_mode != "off" and not self.account_secret:
            raise ValueError("Ads require accounts")
        if self.pilot_secret and (
            not self.gateway_secret
            or len(self.pilot_secret) < 32
            or self.gateway_secret == self.pilot_secret
        ):
            raise ValueError("Pilot requires a separate 32-byte service key and gateway signing")
        if self.candidate_policy == "learned":
            keys = {"bm25", "tfidf"}
            if self.neural_dir:
                keys.add("tower")
            if self.multilingual_dir:
                keys.add("vector")
            if self.graph_enabled:
                keys.add("graph")
            if not keys <= self.channel_weights.keys() or any(
                not 0 < w < 1e6 for w in self.channel_weights.values()
            ):
                raise ValueError("Provide positive weights for all enabled channels")
        if self.itemcf_percent + self.multi_interest_percent > 100:
            raise ValueError("Recommendation allocation exceeds 100 percent")
        return self
