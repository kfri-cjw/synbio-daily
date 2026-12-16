"""Data models for SynBio Daily."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


ItemKind = Literal["paper", "news"]


class FeedItem(BaseModel):
    """A single paper or news article in the digest."""

    id: str = Field(..., description="Stable deduplication key (DOI or normalized URL hash)")
    kind: ItemKind
    title: str
    url: str
    source: str = Field(..., description="Journal, preprint server, or news outlet name")
    published_date: str = Field(..., description="ISO date YYYY-MM-DD")
    authors: str = ""
    doi: str = ""
    abstract: str = ""

    # Scoring / filtering metadata
    relevance_score: float = 0.0
    matched_keywords: list[str] = Field(default_factory=list)

    # LLM-generated Korean enrichment
    ko_title: str = ""
    ko_summary: str = ""
    why_it_matters: str = ""
    category: str = "industry-policy"
    tags: list[str] = Field(default_factory=list)
    importance: int = Field(default=3, ge=1, le=5)
    summarized_by_llm: bool = False


class HighlightPick(BaseModel):
    """Top pick highlighted at the top of the daily digest."""

    item_id: str
    title: str
    reason: str


class DailyDigest(BaseModel):
    """Full structured snapshot of a day's synthetic biology digest."""

    date: str = Field(..., description="Digest date YYYY-MM-DD in configured timezone")
    generated_at: str = Field(..., description="ISO-8601 timestamp with timezone")
    model_used: str = ""
    executive_summary: list[str] = Field(
        default_factory=list,
        description="3-bullet Korean overview of today's synthetic biology trends",
    )
    top_picks: list[HighlightPick] = Field(default_factory=list)
    overview_fallback: bool = Field(
        default=False,
        description="True when the Gemini overview call failed and executive_summary/top_picks are heuristic",
    )
    papers: list[FeedItem] = Field(default_factory=list)
    news: list[FeedItem] = Field(default_factory=list)

    @property
    def total_count(self) -> int:
        return len(self.papers) + len(self.news)

    @property
    def all_items(self) -> list[FeedItem]:
        return [*self.papers, *self.news]
