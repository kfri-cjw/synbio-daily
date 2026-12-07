"""Paper fetchers: bioRxiv API, Europe PMC API, Nature Synthetic Biology RSS, and arXiv API."""

from __future__ import annotations

import logging
import re
from datetime import date, timedelta

import feedparser
import httpx

from ..config import AppConfig
from ..models import FeedItem
from .utils import USER_AGENT, clean_html, make_item_id, normalize_doi, parse_entry_date

logger = logging.getLogger(__name__)


def _format_authors(raw_authors: str | list[str], max_authors: int = 4) -> str:
    if isinstance(raw_authors, str):
        parts = [p.strip() for p in re.split(r";|,(?=\s+[A-Z])", raw_authors) if p.strip()]
    else:
        parts = [a.strip() for a in raw_authors if a and a.strip()]
    if not parts:
        return ""
    if len(parts) <= max_authors:
        return ", ".join(parts)
    return ", ".join(parts[:max_authors]) + f" et al. (+{len(parts) - max_authors})"


def fetch_biorxiv(
    client: httpx.Client,
    cfg: AppConfig,
    start_date: date,
    end_date: date,
) -> list[FeedItem]:
    """Fetch recent preprints from the bioRxiv REST API."""
    src_cfg = cfg.sources.biorxiv
    if not src_cfg.enabled:
        return []

    direct_cats = {c.lower() for c in src_cfg.direct_categories}
    keyword_cats = {c.lower() for c in src_cfg.keyword_categories}
    allowed_cats = direct_cats | keyword_cats

    # Keep the latest version per DOI
    by_doi: dict[str, tuple[int, FeedItem]] = {}
    cursor = 0

    for page in range(src_cfg.max_pages):
        url = (
            f"https://api.biorxiv.org/details/biorxiv/"
            f"{start_date.isoformat()}/{end_date.isoformat()}/{cursor}"
        )
        try:
            resp = client.get(url, timeout=25.0)
            resp.raise_for_status()
            payload = resp.json()
        except Exception as exc:
            logger.warning("bioRxiv fetch failed (page %d): %s", page, exc)
            break

        collection = payload.get("collection") or []
        if not collection:
            break

        for row in collection:
            cat = (row.get("category") or "").strip().lower()
            if allowed_cats and cat not in allowed_cats:
                continue

            doi = normalize_doi(row.get("doi"))
            if not doi:
                continue
            version = int(row.get("version") or 1)
            if doi in by_doi and by_doi[doi][0] >= version:
                continue

            title = clean_html(row.get("title"), max_chars=400)
            abstract = clean_html(row.get("abstract"), max_chars=1800)
            if not title:
                continue

            bonus = 6.0 if cat in direct_cats else 0.0
            item = FeedItem(
                id=make_item_id(doi=doi),
                kind="paper",
                title=title,
                url=f"https://www.biorxiv.org/content/{doi}v{version}",
                source=f"bioRxiv · {row.get('category', 'Preprint').title()}",
                published_date=(row.get("date") or end_date.isoformat())[:10],
                authors=_format_authors(row.get("authors") or ""),
                doi=doi,
                abstract=abstract,
                relevance_score=bonus,
            )
            by_doi[doi] = (version, item)

        messages = payload.get("messages") or [{}]
        total = int(messages[0].get("total") or 0)
        cursor += len(collection)
        if cursor >= total or len(collection) < 100:
            break

    items = [pair[1] for pair in by_doi.values()]
    logger.info("bioRxiv fetched %d candidate preprints", len(items))
    return items


def fetch_europepmc(
    client: httpx.Client,
    cfg: AppConfig,
    start_date: date,
    end_date: date,
) -> list[FeedItem]:
    """Fetch peer-reviewed papers from Europe PMC (PubMed + top synbio journals)."""
    src_cfg = cfg.sources.europepmc
    if not src_cfg.enabled:
        return []

    date_clause = f"FIRST_PDATE:[{start_date.isoformat()} TO {end_date.isoformat()}]"
    queries: list[tuple[str, float]] = []

    if src_cfg.journals:
        journal_clause = " OR ".join(f'JOURNAL:"{j}"' for j in src_cfg.journals)
        queries.append((f"({journal_clause}) AND {date_clause} AND NOT SRC:PPR", 5.0))

    if src_cfg.topic_query:
        queries.append((f"({src_cfg.topic_query}) AND {date_clause} AND NOT SRC:PPR", 2.0))

    flagship_lower = {j.lower() for j in src_cfg.flagship_bonus_journals}
    results_by_id: dict[str, FeedItem] = {}

    for query, base_bonus in queries:
        try:
            resp = client.get(
                "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
                params={
                    "query": query,
                    "resultType": "core",
                    "pageSize": str(src_cfg.page_size),
                    "sort": "P_PDATE_D desc",
                    "format": "json",
                },
                timeout=25.0,
            )
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            logger.warning("Europe PMC query failed: %s", exc)
            continue

        for row in data.get("resultList", {}).get("result", []):
            title = clean_html(row.get("title"), max_chars=400).rstrip(".")
            if not title:
                continue

            doi = normalize_doi(row.get("doi"))
            pmid = (row.get("pmid") or "").strip()
            if doi:
                url = f"https://doi.org/{doi}"
            elif pmid:
                url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
            else:
                url = f"https://europepmc.org/article/{row.get('source', 'MED')}/{row.get('id', '')}"

            journal = (
                row.get("journalInfo", {}).get("journal", {}).get("medlineAbbreviation")
                or row.get("journalTitle")
                or "PubMed"
            )
            pub_date = (row.get("firstPublicationDate") or end_date.isoformat())[:10]
            abstract = clean_html(row.get("abstractText"), max_chars=1800)
            authors = _format_authors(row.get("authorString") or "")

            bonus = base_bonus
            if journal.lower() in flagship_lower:
                bonus += 3.0

            item_id = make_item_id(doi=doi, url=url, title=title)
            existing = results_by_id.get(item_id)
            if existing is None or bonus > existing.relevance_score:
                results_by_id[item_id] = FeedItem(
                    id=item_id,
                    kind="paper",
                    title=title,
                    url=url,
                    source=journal,
                    published_date=pub_date,
                    authors=authors,
                    doi=doi,
                    abstract=abstract,
                    relevance_score=bonus,
                )

    items = list(results_by_id.values())
    logger.info("Europe PMC fetched %d candidate peer-reviewed papers", len(items))
    return items


def fetch_nature_synbio_rss(
    client: httpx.Client,
    cfg: AppConfig,
    start_date: date,
    end_date: date,
) -> list[FeedItem]:
    """Fetch curated Nature portfolio Synthetic Biology subject feed."""
    rss_cfg = cfg.sources.nature_synbio_rss
    if not rss_cfg or not rss_cfg.enabled:
        return []

    try:
        resp = client.get(rss_cfg.url, timeout=20.0)
        resp.raise_for_status()
        parsed = feedparser.parse(resp.text)
    except Exception as exc:
        logger.warning("Nature SynBio RSS fetch failed: %s", exc)
        return []

    items: list[FeedItem] = []
    # Nature subject RSS updates a bit slower than daily preprints; allow slightly wider window
    cutoff = start_date - timedelta(days=4)

    for entry in parsed.entries:
        pub = parse_entry_date(entry)
        if pub and pub < cutoff:
            continue

        title = clean_html(entry.get("title"), max_chars=400)
        link = (entry.get("link") or "").strip()
        if not title or not link:
            continue

        doi = normalize_doi(entry.get("prism_doi") or "")
        if not doi:
            m = re.search(r"nature\.com/articles/([a-z0-9-]+)", link, re.I)
            if m:
                doi = f"10.1038/{m.group(1).lower()}"

        abstract = clean_html(entry.get("summary") or entry.get("description"), max_chars=1800)
        source_name = entry.get("prism_publicationname") or rss_cfg.name
        authors = ""
        if entry.get("authors"):
            authors = _format_authors([a.get("name", "") for a in entry.get("authors", [])])

        items.append(
            FeedItem(
                id=make_item_id(doi=doi, url=link, title=title),
                kind="paper",
                title=title,
                url=link,
                source=source_name,
                published_date=(pub or end_date).isoformat(),
                authors=authors,
                doi=doi,
                abstract=abstract,
                relevance_score=6.5,
            )
        )

    logger.info("Nature SynBio RSS fetched %d candidate papers", len(items))
    return items


def fetch_arxiv(
    client: httpx.Client,
    cfg: AppConfig,
    start_date: date,
    end_date: date,
) -> list[FeedItem]:
    """Fetch recent quantitative biology / Bio-AI preprints from arXiv API."""
    src_cfg = cfg.sources.arxiv
    if not src_cfg.enabled or not src_cfg.categories:
        return []

    cat_query = " OR ".join(f"cat:{c}" for c in src_cfg.categories)
    try:
        resp = client.get(
            "https://export.arxiv.org/api/query",
            params={
                "search_query": cat_query,
                "start": "0",
                "max_results": str(src_cfg.max_results),
                "sortBy": "submittedDate",
                "sortOrder": "descending",
            },
            timeout=25.0,
        )
        resp.raise_for_status()
        parsed = feedparser.parse(resp.text)
    except Exception as exc:
        logger.warning("arXiv fetch failed: %s", exc)
        return []

    items: list[FeedItem] = []
    # arXiv does not publish over weekends; give +2 days slack
    cutoff = start_date - timedelta(days=2)

    for entry in parsed.entries:
        pub = parse_entry_date(entry)
        if pub and pub < cutoff:
            continue

        title = clean_html(entry.get("title"), max_chars=400)
        link = (entry.get("link") or "").strip()
        if not title or not link:
            continue

        abstract = clean_html(entry.get("summary"), max_chars=1800)
        authors = _format_authors([a.get("name", "") for a in entry.get("authors", [])])
        arxiv_id = ""
        m = re.search(r"arxiv\.org/abs/([^v/]+)", link, re.I)
        if m:
            arxiv_id = f"10.48550/arxiv.{m.group(1).lower()}"

        items.append(
            FeedItem(
                id=make_item_id(doi=arxiv_id, url=link, title=title),
                kind="paper",
                title=title,
                url=link,
                source="arXiv · q-bio",
                published_date=(pub or end_date).isoformat(),
                authors=authors,
                doi=arxiv_id,
                abstract=abstract,
                relevance_score=0.0,
            )
        )

    logger.info("arXiv fetched %d candidate preprints", len(items))
    return items


def fetch_all_papers(cfg: AppConfig, start_date: date, end_date: date) -> list[FeedItem]:
    """Run all configured paper fetchers safely."""
    headers = {"User-Agent": USER_AGENT}
    items: list[FeedItem] = []
    with httpx.Client(headers=headers, follow_redirects=True) as client:
        items.extend(fetch_biorxiv(client, cfg, start_date, end_date))
        items.extend(fetch_europepmc(client, cfg, start_date, end_date))
        items.extend(fetch_nature_synbio_rss(client, cfg, start_date, end_date))
        items.extend(fetch_arxiv(client, cfg, start_date, end_date))
    return items
