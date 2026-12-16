"""Configuration loader for SynBio Daily."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


class SiteConfig(BaseModel):
    title: str = "SynBio Daily"
    subtitle: str = "매일 아침 합성생물학 논문 & 뉴스 브리핑"
    description: str = "Daily synthetic biology paper & news digest."
    timezone: str = "Asia/Seoul"
    base_url: str = "https://kfri-cjw.github.io/synbio-daily"
    max_archive_days_in_nav: int = 30
    rss_max_items: int = 50


class LLMConfig(BaseModel):
    model: str = "gemini-4-hydrogen"
    thinking_level: Literal["LOW", "MEDIUM", "HIGH", "XHIGH"] = "LOW"
    batch_size: int = 12
    max_output_tokens: int = 16384
    temperature: float = 0.2
    # Stop starting new per-item batch calls after this many seconds so a Gemini
    # outage cannot push the Actions job past its timeout (the overview call still runs).
    time_budget_sec: int = 600
    # Per-request HTTP timeout. An overloaded Gemini held one request open for 25+ minutes
    # (2026-12-16), which no retry budget can interrupt. The slowest success seen took ~191s.
    request_timeout_sec: int = 240


class LimitsConfig(BaseModel):
    lookback_days: int = 3
    max_papers_per_day: int = 15
    max_news_per_day: int = 10
    seen_retention_days: int = 90


class EnrichmentConfig(BaseModel):
    enrich_paper_abstracts: bool = True
    enrich_news_snippets: bool = True


class CategoryConfig(BaseModel):
    id: str
    label: str
    ko_label: str
    color: str = "#6366f1"


class KeywordsConfig(BaseModel):
    exclude_phrases: list[str] = Field(default_factory=list)
    exclude_sources: list[str] = Field(default_factory=list)
    high_priority: list[str] = Field(default_factory=list)
    medium_priority: list[str] = Field(default_factory=list)


class PubMedQueryConfig(BaseModel):
    term: str
    bonus: float = 4.0


class PubMedSourceConfig(BaseModel):
    enabled: bool = True
    datetype: str = "edat"
    max_results_per_query: int = 40
    queries: list[PubMedQueryConfig] = Field(default_factory=list)


class BioRxivSourceConfig(BaseModel):
    enabled: bool = True
    direct_categories: list[str] = Field(default_factory=lambda: ["synthetic biology"])
    keyword_categories: list[str] = Field(default_factory=list)
    max_pages: int = 12


class EuropePMCSourceConfig(BaseModel):
    enabled: bool = True
    page_size: int = 40
    journals: list[str] = Field(default_factory=list)
    flagship_bonus_journals: list[str] = Field(default_factory=list)
    topic_query: str = 'TITLE_ABS:"synthetic biology"'


class ArxivSourceConfig(BaseModel):
    enabled: bool = True
    categories: list[str] = Field(default_factory=lambda: ["q-bio.BM", "q-bio.MN"])
    max_results: int = 35
    bioai_query: str = ""
    bioai_max_results: int = 20


class RSSFeedConfig(BaseModel):
    enabled: bool = True
    name: str
    url: str
    always_relevant: bool = False
    priority_bonus: float = 0.0


class SourcesConfig(BaseModel):
    pubmed: PubMedSourceConfig = Field(default_factory=PubMedSourceConfig)
    biorxiv: BioRxivSourceConfig = Field(default_factory=BioRxivSourceConfig)
    europepmc: EuropePMCSourceConfig = Field(default_factory=EuropePMCSourceConfig)
    arxiv: ArxivSourceConfig = Field(default_factory=ArxivSourceConfig)
    paper_rss_feeds: list[RSSFeedConfig] = Field(default_factory=list)
    # Legacy single-feed fallback for backward compatibility
    nature_synbio_rss: RSSFeedConfig | None = None
    news_feeds: list[RSSFeedConfig] = Field(default_factory=list)


class AppConfig(BaseModel):
    site: SiteConfig = Field(default_factory=SiteConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    limits: LimitsConfig = Field(default_factory=LimitsConfig)
    enrichment: EnrichmentConfig = Field(default_factory=EnrichmentConfig)
    categories: list[CategoryConfig] = Field(default_factory=list)
    keywords: KeywordsConfig = Field(default_factory=KeywordsConfig)
    sources: SourcesConfig = Field(default_factory=SourcesConfig)

    def category_map(self) -> dict[str, CategoryConfig]:
        return {c.id: c for c in self.categories}


def load_config(path: str | Path = "config.yaml") -> AppConfig:
    """Load YAML configuration with optional environment variable overrides."""
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    cfg = AppConfig.model_validate(raw)

    # Allow clean env overrides (handy for GitHub Actions secrets/vars)
    if env_model := os.getenv("GEMINI_MODEL", "").strip():
        cfg.llm.model = env_model
    if env_base := os.getenv("SITE_BASE_URL", "").strip():
        cfg.site.base_url = env_base.rstrip("/")

    return cfg
