"""Fetchers package for papers and news."""

from .news import enrich_news_snippets, fetch_all_news
from .papers import enrich_paper_abstracts, fetch_all_papers

__all__ = [
    "fetch_all_papers",
    "fetch_all_news",
    "enrich_paper_abstracts",
    "enrich_news_snippets",
]
