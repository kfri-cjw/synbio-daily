"""News & industry RSS fetchers and polite article snippet enrichment for SynBio Daily."""

from __future__ import annotations

import logging
import re
import time
from datetime import date, timedelta

import feedparser
import httpx
from bs4 import BeautifulSoup

from ..config import AppConfig, RSSFeedConfig
from ..models import FeedItem
from .utils import USER_AGENT, clean_html, make_item_id, parse_entry_date

logger = logging.getLogger(__name__)


def _parse_single_feed(
    client: httpx.Client,
    feed_cfg: RSSFeedConfig,
    start_date: date,
    end_date: date,
) -> list[FeedItem]:
    if not feed_cfg.enabled:
        return []

    try:
        resp = client.get(feed_cfg.url, timeout=20.0)
        resp.raise_for_status()
        parsed = feedparser.parse(resp.text)
    except Exception as exc:
        logger.warning("News RSS fetch failed [%s]: %s", feed_cfg.name, exc)
        return []

    is_google_news = "news.google.com" in feed_cfg.url
    cutoff = start_date - timedelta(days=2)
    items: list[FeedItem] = []

    for entry in parsed.entries[:30]:
        pub = parse_entry_date(entry)
        if pub and pub < cutoff:
            continue

        raw_title = clean_html(entry.get("title"), max_chars=400)
        link = (entry.get("link") or "").strip()
        if not raw_title or not link:
            continue

        source_name = feed_cfg.name
        title = raw_title

        # Google News RSS embeds the actual publisher in <source> and appends " - Publisher" to title
        if is_google_news:
            src_obj = entry.get("source")
            pub_name = src_obj.get("title", "").strip() if isinstance(src_obj, dict) else ""
            if pub_name:
                source_name = pub_name
                suffix = f" - {pub_name}"
                if title.endswith(suffix):
                    title = title[: -len(suffix)].strip()

        raw_desc = entry.get("summary") or entry.get("description") or ""
        snippet = clean_html(raw_desc, max_chars=900)

        # Google News descriptions often just duplicate the headline + source name
        if is_google_news and (
            not snippet
            or snippet.lower().startswith(title[:40].lower())
            or len(snippet) < len(title) + 25
        ):
            snippet = ""

        bonus = feed_cfg.priority_bonus + (4.0 if feed_cfg.always_relevant else 0.0)

        items.append(
            FeedItem(
                id=make_item_id(url=link, title=title),
                kind="news",
                title=title,
                url=link,
                source=source_name,
                published_date=(pub or end_date).isoformat(),
                abstract=snippet,
                relevance_score=bonus,
            )
        )

    logger.info("News feed [%s] fetched %d candidates", feed_cfg.name, len(items))
    return items


def _fetch_article_snippet(client: httpx.Client, url: str) -> str:
    """Politely extract og:description/meta description and lead paragraphs from a direct article URL."""
    if "news.google.com" in url:
        return ""
    try:
        resp = client.get(url, timeout=6.0)
        if resp.status_code != 200 or "html" not in (resp.headers.get("content-type") or "").lower():
            return ""
        soup = BeautifulSoup(resp.text[:180_000], "html.parser")

        meta_desc = ""
        for attr, val in (("property", "og:description"), ("name", "description")):
            tag = soup.find("meta", attrs={attr: re.compile(f"^{re.escape(val)}$", re.I)})
            if tag and tag.get("content"):
                candidate = clean_html(tag["content"], max_chars=500)
                if len(candidate) > len(meta_desc):
                    meta_desc = candidate

        # Collect first 2 substantial paragraphs from <article> or main body
        container = soup.find("article") or soup
        paras: list[str] = []
        for p in container.find_all("p", limit=12):
            txt = clean_html(str(p), max_chars=450)
            if len(txt) < 65:
                continue
            low = txt.lower()
            if any(skip in low for skip in ("cookie", "subscribe", "sign in", "javascript", "all rights reserved")):
                continue
            paras.append(txt)
            if len(paras) >= 2:
                break

        combined = " ".join(paras)
        if len(combined) >= 140:
            return clean_html(combined, max_chars=950)
        return meta_desc
    except Exception:
        return ""


def enrich_news_snippets(news_items: list[FeedItem], cfg: AppConfig) -> int:
    """Enrich selected direct-URL news items that have empty or very short RSS snippets."""
    if not cfg.enrichment.enrich_news_snippets:
        return 0

    targets = [
        n
        for n in news_items
        if len(n.abstract.strip()) < 100 and "news.google.com" not in n.url
    ]
    if not targets:
        return 0

    enriched = 0
    headers = {"User-Agent": USER_AGENT}
    with httpx.Client(headers=headers, follow_redirects=True) as client:
        for item in targets:
            snippet = _fetch_article_snippet(client, item.url)
            if len(snippet) > len(item.abstract):
                item.abstract = snippet
                enriched += 1

    logger.info("Enriched snippets for %d/%d direct news items", enriched, len(targets))
    return enriched


def fetch_all_news(cfg: AppConfig, start_date: date, end_date: date) -> list[FeedItem]:
    """Fetch candidate news articles from all configured RSS feeds."""
    headers = {"User-Agent": USER_AGENT}
    items: list[FeedItem] = []
    seen_google = False
    with httpx.Client(headers=headers, follow_redirects=True) as client:
        for feed_cfg in cfg.sources.news_feeds:
            if "news.google.com" in feed_cfg.url:
                if seen_google:
                    time.sleep(0.6)
                seen_google = True
            items.extend(_parse_single_feed(client, feed_cfg, start_date, end_date))
    return items
