"""Paper fetchers: NCBI PubMed E-utilities, bioRxiv API, Europe PMC API, Nature Portfolio RSS, arXiv q-bio & Bio-AI, plus DOI abstract enrichment."""

from __future__ import annotations

import logging
import re
import time
import xml.etree.ElementTree as ET
from datetime import date, timedelta

import feedparser
import httpx
from bs4 import BeautifulSoup

from ..config import AppConfig, RSSFeedConfig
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


_MONTH_MAP = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}


def _parse_pubmed_date(article_el: ET.Element, fallback: date) -> str:
    """Extract YYYY-MM-DD publication or PubMed Entrez date from a PubmedArticle XML node."""
    # Prefer PubMed Entrez date (PubStatus="entrez") or electronic ArticleDate if available
    for path in (
        ".//PubmedData/History/PubMedPubDate[@PubStatus='entrez']",
        ".//MedlineCitation/Article/ArticleDate",
        ".//MedlineCitation/Article/Journal/JournalIssue/PubDate",
    ):
        el = article_el.find(path)
        if el is None:
            continue
        y_raw = (el.findtext("Year") or "").strip()
        if not y_raw.isdigit():
            continue
        year = int(y_raw)
        m_raw = (el.findtext("Month") or "1").strip()
        month = int(m_raw) if m_raw.isdigit() else _MONTH_MAP.get(m_raw[:3].lower(), 1)
        d_raw = (el.findtext("Day") or "1").strip()
        day = int(d_raw) if d_raw.isdigit() else 1
        month = max(1, min(12, month))
        try:
            return date(year, month, max(1, day)).isoformat()
        except ValueError:
            return date(year, month, min(28, max(1, day))).isoformat()
    return fallback.isoformat()


def parse_pubmed_xml(
    xml_text: str,
    pmid_bonus: dict[str, float],
    fallback_date: date,
) -> list[FeedItem]:
    """Parse NCBI PubMed efetch XML response into FeedItem records."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        logger.warning("Failed to parse PubMed efetch XML: %s", exc)
        return []

    items: list[FeedItem] = []
    for art in root.findall(".//PubmedArticle"):
        pmid = (art.findtext(".//MedlineCitation/PMID") or "").strip()
        title_el = art.find(".//MedlineCitation/Article/ArticleTitle")
        if not pmid or title_el is None:
            continue

        title = clean_html("".join(title_el.itertext()), max_chars=400).rstrip(".")
        if not title:
            continue

        # Join structured or plain AbstractText blocks cleanly
        abs_parts: list[str] = []
        for abs_el in art.findall(".//MedlineCitation/Article/Abstract/AbstractText"):
            txt = clean_html("".join(abs_el.itertext()), max_chars=1800)
            if not txt:
                continue
            label = (abs_el.attrib.get("Label") or "").strip()
            abs_parts.append(f"{label}: {txt}" if label and label.upper() != "UNLABELLED" else txt)
        abstract = clean_html(" ".join(abs_parts), max_chars=1800)

        doi = ""
        for aid in art.findall(".//PubmedData/ArticleIdList/ArticleId"):
            if aid.attrib.get("IdType") == "doi" and aid.text:
                doi = normalize_doi(aid.text)
                break

        journal = (
            (art.findtext(".//MedlineCitation/Article/Journal/ISOAbbreviation") or "").strip()
            or (art.findtext(".//MedlineCitation/Article/Journal/Title") or "").strip()
            or "PubMed"
        )

        author_names: list[str] = []
        for auth in art.findall(".//MedlineCitation/Article/AuthorList/Author"):
            last = (auth.findtext("LastName") or "").strip()
            initials = (auth.findtext("Initials") or "").strip()
            collective = (auth.findtext("CollectiveName") or "").strip()
            if last:
                author_names.append(f"{last} {initials}".strip())
            elif collective:
                author_names.append(collective)

        pubmed_url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
        pub_date = _parse_pubmed_date(art, fallback_date)

        items.append(
            FeedItem(
                id=make_item_id(doi=doi, url=pubmed_url, title=title),
                kind="paper",
                title=title,
                url=pubmed_url,
                source=f"PubMed · {journal}",
                published_date=pub_date,
                authors=_format_authors(author_names),
                doi=doi,
                abstract=abstract,
                relevance_score=pmid_bonus.get(pmid, 4.0),
            )
        )
    return items


def fetch_pubmed(
    client: httpx.Client,
    cfg: AppConfig,
    start_date: date,
    end_date: date,
) -> list[FeedItem]:
    """Fetch newly indexed PubMed papers directly via NCBI E-utilities (same engine as My NCBI alerts)."""
    src_cfg = cfg.sources.pubmed
    if not src_cfg.enabled or not src_cfg.queries:
        return []

    reldate = max(1, (end_date - start_date).days + 1)
    pmid_bonus: dict[str, float] = {}
    ordered_pmids: list[str] = []

    for idx, q_cfg in enumerate(src_cfg.queries):
        if idx > 0:
            time.sleep(0.4)  # Stay well within NCBI's 3 req/sec guideline
        try:
            resp = client.get(
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
                params={
                    "db": "pubmed",
                    "term": q_cfg.term,
                    "reldate": str(reldate),
                    "datetype": src_cfg.datetype,
                    "retmax": str(src_cfg.max_results_per_query),
                    "retmode": "json",
                    "sort": "pub+date",
                },
                timeout=20.0,
            )
            resp.raise_for_status()
            idlist = resp.json().get("esearchresult", {}).get("idlist") or []
            for pmid in idlist:
                if pmid not in pmid_bonus:
                    ordered_pmids.append(pmid)
                    pmid_bonus[pmid] = q_cfg.bonus
                else:
                    pmid_bonus[pmid] = max(pmid_bonus[pmid], q_cfg.bonus)
        except Exception as exc:
            logger.warning("PubMed esearch failed [%s]: %s", q_cfg.term[:40], exc)

    if not ordered_pmids:
        logger.info("PubMed fetched 0 candidate papers")
        return []

    items: list[FeedItem] = []
    # Fetch full PubMed XML records in chunks of 50 PMIDs
    for start in range(0, len(ordered_pmids), 50):
        chunk = ordered_pmids[start : start + 50]
        time.sleep(0.4)
        try:
            resp = client.get(
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
                params={
                    "db": "pubmed",
                    "id": ",".join(chunk),
                    "retmode": "xml",
                },
                timeout=25.0,
            )
            resp.raise_for_status()
            items.extend(parse_pubmed_xml(resp.text, pmid_bonus, end_date))
        except Exception as exc:
            logger.warning("PubMed efetch failed (chunk %d): %s", start, exc)

    logger.info("PubMed E-utilities fetched %d candidate papers (%d PMIDs)", len(items), len(ordered_pmids))
    return items


def fetch_biorxiv(
    client: httpx.Client,
    cfg: AppConfig,
    start_date: date,
    end_date: date,
) -> list[FeedItem]:
    """Fetch recent preprints from the bioRxiv REST API (scans up to max_pages * 100 preprints)."""
    src_cfg = cfg.sources.biorxiv
    if not src_cfg.enabled:
        return []

    direct_cats = {c.lower() for c in src_cfg.direct_categories}
    keyword_cats = {c.lower() for c in src_cfg.keyword_categories}
    allowed_cats = direct_cats | keyword_cats

    # Keep the latest version per DOI
    by_doi: dict[str, tuple[int, FeedItem]] = {}
    cursor = 0
    pages_fetched = 0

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
        pages_fetched += 1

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
    logger.info("bioRxiv fetched %d candidate preprints (%d pages scanned)", len(items), pages_fetched)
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


def _fetch_single_paper_rss(
    client: httpx.Client,
    rss_cfg: RSSFeedConfig,
    start_date: date,
    end_date: date,
) -> list[FeedItem]:
    if not rss_cfg.enabled:
        return []

    try:
        resp = client.get(rss_cfg.url, timeout=20.0)
        resp.raise_for_status()
        parsed = feedparser.parse(resp.text)
    except Exception as exc:
        logger.warning("Paper RSS fetch failed [%s]: %s", rss_cfg.name, exc)
        return []

    items: list[FeedItem] = []
    # Portfolio RSS feeds publish weekly/biweekly batches; allow +4 days window (dedup handles repeats)
    cutoff = start_date - timedelta(days=4)

    for entry in parsed.entries[:25]:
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
        # Nature RDF feeds sometimes put just "Journal, Published online: ..." in description; treat as empty
        if re.match(r"^Nature[\w\s]*,\s*Published online:", abstract, re.I) and len(abstract) < 160:
            abstract = ""

        source_name = entry.get("prism_publicationname") or rss_cfg.name
        authors = ""
        if entry.get("authors"):
            authors = _format_authors([a.get("name", "") for a in entry.get("authors", [])])

        base_bonus = rss_cfg.priority_bonus if rss_cfg.always_relevant else max(0.0, rss_cfg.priority_bonus - 2.0)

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
                relevance_score=base_bonus,
            )
        )

    logger.info("Paper RSS [%s] fetched %d candidates", rss_cfg.name, len(items))
    return items


def fetch_paper_rss_feeds(
    client: httpx.Client,
    cfg: AppConfig,
    start_date: date,
    end_date: date,
) -> list[FeedItem]:
    """Fetch curated journal/subject paper RSS feeds (Nature SynBio, Nat Biotechnol, Nat Chem Biol, etc.)."""
    feeds = list(cfg.sources.paper_rss_feeds)
    if not feeds and cfg.sources.nature_synbio_rss:
        feeds.append(cfg.sources.nature_synbio_rss)

    items: list[FeedItem] = []
    for rss_cfg in feeds:
        items.extend(_fetch_single_paper_rss(client, rss_cfg, start_date, end_date))
    return items


def _run_arxiv_query(
    client: httpx.Client,
    search_query: str,
    max_results: int,
    source_label: str,
    start_date: date,
    end_date: date,
    base_bonus: float = 0.0,
) -> list[FeedItem]:
    try:
        resp = client.get(
            "https://export.arxiv.org/api/query",
            params={
                "search_query": search_query,
                "start": "0",
                "max_results": str(max_results),
                "sortBy": "submittedDate",
                "sortOrder": "descending",
            },
            timeout=25.0,
        )
        resp.raise_for_status()
        parsed = feedparser.parse(resp.text)
    except Exception as exc:
        logger.warning("arXiv fetch failed [%s]: %s", source_label, exc)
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
                source=source_label,
                published_date=(pub or end_date).isoformat(),
                authors=authors,
                doi=arxiv_id,
                abstract=abstract,
                relevance_score=base_bonus,
            )
        )

    logger.info("arXiv [%s] fetched %d candidate preprints", source_label, len(items))
    return items


def fetch_arxiv(
    client: httpx.Client,
    cfg: AppConfig,
    start_date: date,
    end_date: date,
) -> list[FeedItem]:
    """Fetch recent q-bio and cs.LG/cs.AI Bio-AI preprints from arXiv API."""
    src_cfg = cfg.sources.arxiv
    if not src_cfg.enabled:
        return []

    items: list[FeedItem] = []
    if src_cfg.categories:
        cat_query = " OR ".join(f"cat:{c}" for c in src_cfg.categories)
        items.extend(
            _run_arxiv_query(
                client,
                search_query=cat_query,
                max_results=src_cfg.max_results,
                source_label="arXiv · q-bio",
                start_date=start_date,
                end_date=end_date,
                base_bonus=0.0,
            )
        )

    if src_cfg.bioai_query:
        items.extend(
            _run_arxiv_query(
                client,
                search_query=src_cfg.bioai_query,
                max_results=src_cfg.bioai_max_results,
                source_label="arXiv · Bio-AI",
                start_date=start_date,
                end_date=end_date,
                base_bonus=2.0,
            )
        )

    return items


def _lookup_abstract_europepmc(client: httpx.Client, doi: str) -> tuple[str, str]:
    """Return (abstract, authors) from Europe PMC for a given DOI."""
    try:
        resp = client.get(
            "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
            params={"query": f'DOI:"{doi}"', "resultType": "core", "format": "json"},
            timeout=10.0,
        )
        resp.raise_for_status()
        results = resp.json().get("resultList", {}).get("result") or []
        if results:
            row = results[0]
            abs_text = clean_html(row.get("abstractText"), max_chars=1800)
            authors = _format_authors(row.get("authorString") or "")
            return abs_text, authors
    except Exception:
        pass
    return "", ""


def _lookup_abstract_crossref(client: httpx.Client, doi: str) -> tuple[str, str]:
    """Return (abstract, authors) from Crossref REST API for a given DOI."""
    try:
        resp = client.get(f"https://api.crossref.org/works/{doi}", timeout=10.0)
        resp.raise_for_status()
        msg = resp.json().get("message") or {}
        abs_text = clean_html(msg.get("abstract"), max_chars=1800)
        raw_authors = msg.get("author") or []
        names = [
            f"{a.get('given', '')} {a.get('family', '')}".strip()
            for a in raw_authors
            if a.get("family")
        ]
        return abs_text, _format_authors(names)
    except Exception:
        pass
    return "", ""


def _lookup_abstract_webpage(client: httpx.Client, url: str) -> str:
    """Polite meta-tag / abstract-section extraction for publisher landing pages (e.g. Nature)."""
    try:
        resp = client.get(url, timeout=8.0)
        if resp.status_code != 200 or "html" not in (resp.headers.get("content-type") or "").lower():
            return ""
        soup = BeautifulSoup(resp.text[:250_000], "html.parser")
        # 1) Nature / Springer abstract container
        abs_div = soup.find("div", id=re.compile(r"^Abs\d+-content$"))
        if abs_div:
            text = clean_html(str(abs_div), max_chars=1800)
            if len(text) >= 120:
                return text
        # 2) Scholarly meta description tags
        for attr, val in (
            ("name", "dc.description"),
            ("name", "citation_abstract"),
            ("property", "og:description"),
            ("name", "description"),
        ):
            tag = soup.find("meta", attrs={attr: re.compile(f"^{re.escape(val)}$", re.I)})
            if tag and tag.get("content"):
                text = clean_html(tag["content"], max_chars=1500)
                if len(text) >= 100:
                    return text
    except Exception:
        pass
    return ""


def enrich_paper_abstracts(papers: list[FeedItem], cfg: AppConfig) -> int:
    """Fill missing/short abstracts on selected papers via Europe PMC -> Crossref -> meta tags."""
    if not cfg.enrichment.enrich_paper_abstracts:
        return 0

    targets = [p for p in papers if len(p.abstract.strip()) < 160]
    if not targets:
        return 0

    enriched = 0
    headers = {"User-Agent": USER_AGENT}
    with httpx.Client(headers=headers, follow_redirects=True) as client:
        for paper in targets:
            found_abs = ""
            found_authors = ""
            if paper.doi:
                found_abs, found_authors = _lookup_abstract_europepmc(client, paper.doi)
                if len(found_abs) < 120:
                    cr_abs, cr_authors = _lookup_abstract_crossref(client, paper.doi)
                    if len(cr_abs) > len(found_abs):
                        found_abs = cr_abs
                    if not found_authors and cr_authors:
                        found_authors = cr_authors
            if len(found_abs) < 120 and paper.url:
                web_abs = _lookup_abstract_webpage(client, paper.url)
                if len(web_abs) > len(found_abs):
                    found_abs = web_abs

            if found_authors and not paper.authors:
                paper.authors = found_authors
            if len(found_abs) > len(paper.abstract):
                paper.abstract = found_abs
                enriched += 1

    logger.info("Enriched abstracts for %d/%d selected papers lacking RSS abstracts", enriched, len(targets))
    return enriched


def fetch_all_papers(cfg: AppConfig, start_date: date, end_date: date) -> list[FeedItem]:
    """Run all configured paper fetchers safely."""
    headers = {"User-Agent": USER_AGENT}
    items: list[FeedItem] = []
    with httpx.Client(headers=headers, follow_redirects=True) as client:
        items.extend(fetch_pubmed(client, cfg, start_date, end_date))
        items.extend(fetch_biorxiv(client, cfg, start_date, end_date))
        items.extend(fetch_europepmc(client, cfg, start_date, end_date))
        items.extend(fetch_paper_rss_feeds(client, cfg, start_date, end_date))
        items.extend(fetch_arxiv(client, cfg, start_date, end_date))
    return items
