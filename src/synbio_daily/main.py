"""CLI entrypoint for SynBio Daily."""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from .builder import build_site, save_digest_json
from .config import load_config
from .fetchers import (
    enrich_news_snippets,
    enrich_paper_abstracts,
    fetch_all_news,
    fetch_all_papers,
)
from .fetchers.utils import title_fingerprint
from .filter import load_seen, save_seen, score_and_select
from .models import DailyDigest, FeedItem
from .repair_check import overview_is_fallback
from .summarizer import repair_with_gemini, summarize_with_gemini

logger = logging.getLogger("synbio_daily")


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def _merge_items(existing: list[FeedItem], incoming: list[FeedItem]) -> list[FeedItem]:
    """Merge incoming items into existing list without duplicates (preserving existing summaries)."""
    merged = list(existing)
    known_ids = {it.id for it in existing}
    known_fps = {title_fingerprint(it.title)[:48] for it in existing if title_fingerprint(it.title)}
    for item in incoming:
        fp = title_fingerprint(item.title)[:48]
        if item.id in known_ids or (fp and fp in known_fps):
            continue
        merged.append(item)
        known_ids.add(item.id)
        if fp:
            known_fps.add(fp)
    return merged


def _repair_digest(
    cfg,
    today_json: Path,
    digests_dir: Path,
    docs_dir: Path,
    now: datetime,
    use_llm: bool,
) -> int:
    """Retry Gemini on an existing digest without fetching; seen.json stays as it is."""
    try:
        digest = DailyDigest.model_validate_json(today_json.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.error("Could not load %s for repair: %s", today_json, exc)
        return 1

    pending = sum(1 for it in digest.all_items if not it.summarized_by_llm)
    logger.info(
        "Repairing digest %s: %d/%d items without a Gemini summary, overview fallback=%s",
        digest.date,
        pending,
        digest.total_count,
        overview_is_fallback(digest.model_dump()),
    )
    result = repair_with_gemini(digest, cfg, use_llm=use_llm)
    if result is None:
        logger.info("Nothing improved for %s; leaving the digest unchanged.", digest.date)
        return 0

    digest.model_used, digest.executive_summary, digest.top_picks, digest.overview_fallback = result
    digest.generated_at = now.isoformat(timespec="seconds")
    json_path = save_digest_json(digest, digests_dir)
    still_pending = sum(1 for it in digest.all_items if not it.summarized_by_llm)
    logger.info(
        "Saved repaired digest to %s (%d/%d items still without a Gemini summary, overview fallback=%s)",
        json_path,
        still_pending,
        digest.total_count,
        digest.overview_fallback,
    )
    build_site(cfg, digests_dir, docs_dir)
    return 0


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="synbio-daily",
        description="Fetch daily synthetic biology papers & news, summarize with Gemini 4 Hydrogen, and build GitHub Pages HTML/RSS.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config.yaml"),
        help="Path to config.yaml (default: ./config.yaml)",
    )
    parser.add_argument(
        "--date",
        type=str,
        default="",
        help="Override digest date YYYY-MM-DD (default: today in configured timezone)",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=0,
        help="Override lookback_days from config.yaml",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Skip Gemini API calls and generate digest with original titles/abstracts",
    )
    parser.add_argument(
        "--no-save-seen",
        action="store_true",
        help="Do not update data/seen.json (useful for repeated local tests)",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--fresh",
        action="store_true",
        help="Overwrite today's digest from scratch (ignores today's entries in seen.json and existing today snapshot)",
    )
    mode.add_argument(
        "--repair",
        action="store_true",
        help="No fetching: retry Gemini for items in today's digest that an earlier run left unsummarized, "
        "and regenerate the 3-line overview/Top Picks",
    )
    parser.add_argument(
        "--rebuild-only",
        action="store_true",
        help="Skip fetching/LLM and only rebuild docs/ HTML & RSS from data/digests/*.json",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable debug logging",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    _configure_logging(args.verbose)

    root = args.config.resolve().parent
    cfg = load_config(args.config)

    data_dir = root / "data"
    digests_dir = data_dir / "digests"
    seen_path = data_dir / "seen.json"
    docs_dir = root / "docs"

    if args.rebuild_only:
        written = build_site(cfg, digests_dir, docs_dir)
        logger.info("Rebuild complete (%d files written).", len(written))
        return 0

    tz = ZoneInfo(cfg.site.timezone)
    now = datetime.now(tz)
    target_date = date.fromisoformat(args.date) if args.date else now.date()
    target_iso = target_date.isoformat()
    lookback = args.days if args.days > 0 else cfg.limits.lookback_days
    start_date = target_date - timedelta(days=lookback)

    logger.info(
        "Running SynBio Daily for %s (window: %s .. %s, fresh=%s)",
        target_iso,
        start_date.isoformat(),
        target_iso,
        args.fresh,
    )

    today_json = digests_dir / f"{target_iso}.json"
    if args.repair:
        if today_json.exists():
            return _repair_digest(cfg, today_json, digests_dir, docs_dir, now, use_llm=not args.no_llm)
        logger.warning("--repair: no digest for %s yet; running the normal pipeline instead.", target_iso)

    seen = load_seen(seen_path)
    existing_today: DailyDigest | None = None

    if args.fresh:
        # Ignore entries first seen today so today's digest can be rebuilt cleanly from scratch
        seen = {k: v for k, v in seen.items() if v != target_iso}
    elif today_json.exists():
        try:
            existing_today = DailyDigest.model_validate_json(today_json.read_text(encoding="utf-8"))
            logger.info(
                "Found existing digest for %s (%d papers, %d news); new items will be merged.",
                target_iso,
                len(existing_today.papers),
                len(existing_today.news),
            )
        except Exception as exc:
            logger.warning("Could not load existing digest %s: %s", today_json, exc)

    # 1. Fetch candidates
    raw_papers = fetch_all_papers(cfg, start_date, target_date)
    raw_news = fetch_all_news(cfg, start_date, target_date)

    # 2. Deduplicate, score, and select top items
    papers = score_and_select(
        raw_papers,
        cfg,
        seen,
        max_items=cfg.limits.max_papers_per_day,
        min_score=2.0,
    )

    # Prevent papers already chosen (today or newly selected) from re-appearing as duplicate entries in News
    seen_for_news = dict(seen)
    for p in [*(existing_today.papers if existing_today else []), *papers]:
        seen_for_news[p.id] = target_iso
        fp = title_fingerprint(p.title)
        if fp:
            seen_for_news[f"fp:{fp[:48]}"] = target_iso

    news = score_and_select(
        raw_news,
        cfg,
        seen_for_news,
        max_items=cfg.limits.max_news_per_day,
        min_score=2.0,
    )

    combined = [*papers, *news]
    logger.info("Selected %d new papers and %d new news items", len(papers), len(news))

    # If nothing new arrived on a repeated same-day run, preserve existing today's digest intact
    if not combined and existing_today is not None:
        logger.info("No new items to add to %s; rebuilding site from existing digest.", target_iso)
        build_site(cfg, digests_dir, docs_dir)
        return 0

    # 2.5. Enrich missing abstracts / direct news snippets before summarization
    enrich_paper_abstracts(papers, cfg)
    enrich_news_snippets(news, cfg)

    # 3. Summarize newly selected items with Gemini 4 Hydrogen (or fallback)
    model_used, exec_summary, top_picks, overview_fallback = summarize_with_gemini(
        combined,
        cfg,
        use_llm=not args.no_llm,
    )

    if existing_today is not None:
        merged_papers = _merge_items(existing_today.papers, papers)
        merged_news = _merge_items(existing_today.news, news)
        # Keep the richer overview/top_picks: a Gemini-written one beats a heuristic fallback,
        # then the one covering more items wins
        existing_rank = (not overview_is_fallback(existing_today.model_dump()), existing_today.total_count)
        if existing_today.executive_summary and existing_rank > (not overview_fallback, len(combined)):
            exec_summary = existing_today.executive_summary
            top_picks = existing_today.top_picks or top_picks
            model_used = existing_today.model_used or model_used
            overview_fallback = not existing_rank[0]
        final_papers = merged_papers
        final_news = merged_news
    else:
        final_papers = papers
        final_news = news

    digest = DailyDigest(
        date=target_iso,
        generated_at=now.isoformat(timespec="seconds"),
        model_used=model_used,
        executive_summary=exec_summary,
        top_picks=top_picks,
        overview_fallback=overview_fallback,
        papers=final_papers,
        news=final_news,
    )

    # 4. Save snapshot, update seen store, and build static HTML + RSS
    json_path = save_digest_json(digest, digests_dir)
    logger.info("Saved digest snapshot to %s", json_path)

    if not args.no_save_seen and combined:
        save_seen(
            seen_path,
            seen,
            [*final_papers, *final_news],
            today=target_date,
            retention_days=cfg.limits.seen_retention_days,
        )
        logger.info("Updated seen store at %s", seen_path)

    build_site(cfg, digests_dir, docs_dir)
    logger.info(
        "Done! Open %s to preview today's digest (%d papers, %d news).",
        docs_dir / "index.html",
        len(final_papers),
        len(final_news),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
