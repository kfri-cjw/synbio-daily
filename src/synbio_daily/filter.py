"""Deduplication, relevance scoring, and top-N selection."""

from __future__ import annotations

import json
import logging
import re
from datetime import date, timedelta
from pathlib import Path

from .config import AppConfig
from .fetchers.utils import title_fingerprint
from .models import FeedItem

logger = logging.getLogger(__name__)


def load_seen(path: Path) -> dict[str, str]:
    """Load map of item_id -> YYYY-MM-DD date first seen."""
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {str(k): str(v) for k, v in data.items()}
    except Exception as exc:
        logger.warning("Failed to read seen store %s: %s", path, exc)
    return {}


def save_seen(
    path: Path,
    seen: dict[str, str],
    new_items: list[FeedItem],
    today: date,
    retention_days: int = 90,
) -> None:
    """Persist newly included items and prune entries older than retention_days."""
    cutoff = (today - timedelta(days=retention_days)).isoformat()
    pruned = {k: v for k, v in seen.items() if v >= cutoff}
    today_iso = today.isoformat()
    for item in new_items:
        pruned[item.id] = today_iso
        fp = title_fingerprint(item.title)
        if fp:
            pruned[f"fp:{fp[:48]}"] = today_iso

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(pruned, indent=2, sort_keys=True), encoding="utf-8")


def _compile_patterns(keywords: list[str]) -> list[tuple[str, re.Pattern[str]]]:
    compiled: list[tuple[str, re.Pattern[str]]] = []
    for kw in keywords:
        kw_clean = kw.strip()
        if not kw_clean:
            continue
        # Word-boundary match to avoid spurious substring matches
        pattern = re.compile(rf"(?<!\w){re.escape(kw_clean)}(?!\w)", re.IGNORECASE)
        compiled.append((kw_clean, pattern))
    return compiled


def score_and_select(
    items: list[FeedItem],
    cfg: AppConfig,
    seen: dict[str, str],
    max_items: int,
    min_score: float = 2.0,
) -> list[FeedItem]:
    """Deduplicate items (against seen store and intra-batch) and pick top relevance items."""
    exclude_terms = [p.strip().lower() for p in cfg.keywords.exclude_phrases if p.strip()]
    high_pats = _compile_patterns(cfg.keywords.high_priority)
    med_pats = _compile_patterns(cfg.keywords.medium_priority)

    deduped_by_id: dict[str, FeedItem] = {}
    seen_fps: set[str] = set()

    for item in items:
        fp_key = f"fp:{title_fingerprint(item.title)[:48]}"
        if item.id in seen or fp_key in seen:
            continue

        # Score against title (1.5x weight) + abstract
        title_text = item.title
        full_text = f"{item.title} {item.abstract}"
        full_lower = full_text.lower()

        # Drop known off-topic false positives (e.g., clinical cfDNA, errata/corrections)
        if any(ex in full_lower for ex in exclude_terms):
            continue

        score = item.relevance_score
        matched: list[str] = []

        for kw, pat in high_pats:
            if pat.search(title_text):
                score += 6.0
                matched.append(kw)
            elif pat.search(full_text):
                score += 4.0
                matched.append(kw)

        for kw, pat in med_pats:
            if pat.search(title_text):
                score += 3.0
                matched.append(kw)
            elif pat.search(full_text):
                score += 2.0
                matched.append(kw)

        if score < min_score:
            continue

        item.relevance_score = round(score, 2)
        item.matched_keywords = list(dict.fromkeys(matched))[:8]

        # Intra-batch deduplication by ID or normalized title fingerprint
        if item.id in deduped_by_id:
            if item.relevance_score > deduped_by_id[item.id].relevance_score:
                deduped_by_id[item.id] = item
            continue
        if fp_key in seen_fps:
            continue
        seen_fps.add(fp_key)
        deduped_by_id[item.id] = item

    ranked = sorted(
        deduped_by_id.values(),
        key=lambda x: (x.relevance_score, x.published_date),
        reverse=True,
    )
    selected = ranked[:max_items]
    logger.info(
        "Filtered %d candidates -> %d relevant unique -> kept top %d",
        len(items),
        len(ranked),
        len(selected),
    )
    return selected
