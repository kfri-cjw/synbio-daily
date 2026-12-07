"""Static HTML & RSS 2.0 site builder for GitHub Pages (docs/)."""

from __future__ import annotations

import logging
import re
from collections import Counter
from datetime import datetime, timezone
from email.utils import format_datetime
from pathlib import Path

from jinja2 import Environment, FileSystemLoader

from .config import AppConfig
from .models import DailyDigest

logger = logging.getLogger(__name__)

TEMPLATES_DIR = Path(__file__).parent / "templates"


def _dom_id(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "-", value).strip("-")


def _cdata_safe(value: str) -> str:
    return (value or "").replace("]]>", "]]]]><![CDATA[>")


def _make_jinja_env() -> Environment:
    env = Environment(
        loader=FileSystemLoader(str(TEMPLATES_DIR)),
        autoescape=True,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    env.filters["dom_id"] = _dom_id
    env.filters["cdata_safe"] = _cdata_safe
    return env


def load_all_digests(digests_dir: Path) -> list[DailyDigest]:
    """Load all saved JSON digest snapshots sorted newest-first."""
    if not digests_dir.exists():
        return []
    digests: list[DailyDigest] = []
    for path in sorted(digests_dir.glob("*.json"), reverse=True):
        try:
            digests.append(DailyDigest.model_validate_json(path.read_text(encoding="utf-8")))
        except Exception as exc:
            logger.warning("Skipping corrupt digest JSON %s: %s", path, exc)
    digests.sort(key=lambda d: d.date, reverse=True)
    return digests


def save_digest_json(digest: DailyDigest, digests_dir: Path) -> Path:
    """Save a daily digest snapshot as JSON for future rebuilds."""
    digests_dir.mkdir(parents=True, exist_ok=True)
    out = digests_dir / f"{digest.date}.json"
    out.write_text(digest.model_dump_json(indent=2), encoding="utf-8")
    return out


def _to_rfc2822(date_str: str) -> str:
    try:
        dt = datetime.fromisoformat(date_str)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return format_datetime(dt)
    except ValueError:
        return format_datetime(datetime.now(timezone.utc))


def build_site(
    cfg: AppConfig,
    digests_dir: Path,
    docs_dir: Path,
) -> list[Path]:
    """Render docs/index.html, docs/archive/YYYY-MM-DD.html, and docs/feed.xml from saved digests."""
    digests = load_all_digests(digests_dir)
    if not digests:
        logger.warning("No digest JSON files found in %s; nothing to render.", digests_dir)
        return []

    env = _make_jinja_env()
    html_tpl = env.get_template("digest.html.j2")
    rss_tpl = env.get_template("feed.xml.j2")

    docs_dir.mkdir(parents=True, exist_ok=True)
    archive_dir = docs_dir / "archive"
    archive_dir.mkdir(parents=True, exist_ok=True)
    nojekyll = docs_dir / ".nojekyll"
    if not nojekyll.exists():
        nojekyll.write_text("", encoding="utf-8")

    archive_dates = [d.date for d in digests[: cfg.site.max_archive_days_in_nav]]
    latest_date = digests[0].date
    cat_map = cfg.category_map()

    written: list[Path] = []

    for idx, digest in enumerate(digests):
        all_items = sorted(
            digest.all_items,
            key=lambda x: (x.importance, x.relevance_score, x.published_date),
            reverse=True,
        )
        cat_counts = Counter(item.category for item in all_items)

        common_ctx = {
            "site": cfg.site,
            "digest": digest,
            "items": all_items,
            "categories": cfg.categories,
            "category_map": cat_map,
            "category_counts": cat_counts,
            "archive_dates": archive_dates,
            "latest_date": latest_date,
        }

        # Render archive page
        archive_html = html_tpl.render(**common_ctx, root_prefix="../")
        archive_path = archive_dir / f"{digest.date}.html"
        archive_path.write_text(archive_html, encoding="utf-8")
        written.append(archive_path)

        # Latest digest also becomes docs/index.html
        if idx == 0:
            index_html = html_tpl.render(**common_ctx, root_prefix="")
            index_path = docs_dir / "index.html"
            index_path.write_text(index_html, encoding="utf-8")
            written.append(index_path)

    # Render RSS 2.0 feed across recent digests
    rss_entries = []
    for digest in digests[:7]:
        for item in sorted(digest.all_items, key=lambda x: (x.importance, x.relevance_score), reverse=True):
            cat_obj = cat_map.get(item.category)
            rss_entries.append(
                {
                    "digest_date": digest.date,
                    "item": item,
                    "category_label": cat_obj.label if cat_obj else item.category,
                    "pub_rfc2822": _to_rfc2822(item.published_date),
                }
            )
            if len(rss_entries) >= cfg.site.rss_max_items:
                break
        if len(rss_entries) >= cfg.site.rss_max_items:
            break

    rss_xml = rss_tpl.render(
        site=cfg.site,
        build_rfc2822=format_datetime(datetime.now(timezone.utc)),
        entries=rss_entries,
    )
    rss_path = docs_dir / "feed.xml"
    rss_path.write_text(rss_xml, encoding="utf-8")
    written.append(rss_path)

    logger.info("Built GitHub Pages site (%d files) in %s", len(written), docs_dir)
    return written
