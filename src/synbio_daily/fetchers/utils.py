"""Shared utilities for HTTP fetching, HTML cleaning, date parsing, and canonical IDs."""

from __future__ import annotations

import calendar
import hashlib
import re
from datetime import date, datetime, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from bs4 import BeautifulSoup

USER_AGENT = "SynBioDailyBot/1.0 (+https://github.com/synbio-daily)"

_TRACKING_PARAMS = {
    "utm_source",
    "utm_medium",
    "utm_campaign",
    "utm_term",
    "utm_content",
    "fbclid",
    "gclid",
    "mc_cid",
    "mc_eid",
    "oc",
}


def clean_html(raw: str | None, max_chars: int = 1800) -> str:
    """Strip HTML tags and normalize whitespace cleanly."""
    if not raw:
        return ""
    soup = BeautifulSoup(raw, "html.parser")
    text = soup.get_text(" ", strip=True)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > max_chars:
        text = text[: max_chars - 1].rsplit(" ", 1)[0] + "…"
    return text


def normalize_doi(doi: str | None) -> str:
    """Normalize DOI string to lowercase bare identifier (e.g., 10.1101/...)."""
    if not doi:
        return ""
    cleaned = doi.strip().lower()
    cleaned = re.sub(r"^https?://(dx\.)?doi\.org/", "", cleaned)
    cleaned = re.sub(r"^doi:\s*", "", cleaned)
    return cleaned.strip()


def normalize_url(url: str) -> str:
    """Canonicalize URL by removing tracking params and trailing slashes."""
    parsed = urlparse(url.strip())
    query = [(k, v) for k, v in parse_qsl(parsed.query) if k.lower() not in _TRACKING_PARAMS]
    normalized = parsed._replace(
        scheme=parsed.scheme.lower() or "https",
        netloc=parsed.netloc.lower(),
        path=parsed.path.rstrip("/") or "/",
        query=urlencode(query),
        fragment="",
    )
    return urlunparse(normalized)


def make_item_id(doi: str = "", url: str = "", title: str = "") -> str:
    """Produce a deterministic deduplication ID."""
    norm_doi = normalize_doi(doi)
    if norm_doi:
        return f"doi:{norm_doi}"
    if url:
        norm_url = normalize_url(url)
        digest = hashlib.sha1(norm_url.encode("utf-8")).hexdigest()[:14]
        return f"url:{digest}"
    digest = hashlib.sha1(title.strip().lower().encode("utf-8")).hexdigest()[:14]
    return f"title:{digest}"


def title_fingerprint(title: str) -> str:
    """Normalized Unicode fingerprint (ASCII + Hangul/etc.) for cross-source title dedup."""
    return re.sub(r"[^\w]+", "", title.lower()).replace("_", "")


def parse_entry_date(entry: dict) -> date | None:
    """Extract a UTC date from a feedparser entry."""
    for key in ("published_parsed", "updated_parsed"):
        parsed = entry.get(key)
        if parsed:
            try:
                ts = calendar.timegm(parsed)
                return datetime.fromtimestamp(ts, tz=timezone.utc).date()
            except Exception:
                pass

    for key in ("published", "updated", "dc_date"):
        val = entry.get(key)
        if not val or not isinstance(val, str):
            continue
        # Try ISO-8601 first
        try:
            return datetime.fromisoformat(val.replace("Z", "+00:00")).date()
        except ValueError:
            pass
        # Try RFC 2822
        try:
            return parsedate_to_datetime(val).date()
        except Exception:
            pass
        # Try bare YYYY-MM-DD prefix
        m = re.match(r"(\d{4}-\d{2}-\d{2})", val.strip())
        if m:
            try:
                return date.fromisoformat(m.group(1))
            except ValueError:
                pass
    return None
