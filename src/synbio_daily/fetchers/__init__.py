"""Fetchers package for papers and news."""

from .news import fetch_all_news
from .papers import fetch_all_papers

__all__ = ["fetch_all_papers", "fetch_all_news"]
