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
from .models import DailyDigest
from .summarizer import summarize_with_gemini

logger = logging.getLogger("synbio_daily")


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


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
    lookback = args.days if args.days > 0 else cfg.limits.lookback_days
    start_date = target_date - timedelta(days=lookback)

    logger.info(
        "Running SynBio Daily for %s (window: %s .. %s)",
        target_date.isoformat(),
        start_date.isoformat(),
        target_date.isoformat(),
    )

    seen = load_seen(seen_path)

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

    # Prevent papers already chosen from re-appearing as duplicate entries in News
    seen_for_news = dict(seen)
    for p in papers:
        seen_for_news[p.id] = target_date.isoformat()
        fp = title_fingerprint(p.title)
        if fp:
            seen_for_news[f"fp:{fp[:48]}"] = target_date.isoformat()

    news = score_and_select(
        raw_news,
        cfg,
        seen_for_news,
        max_items=cfg.limits.max_news_per_day,
        min_score=2.0,
    )

    combined = [*papers, *news]
    logger.info("Selected %d papers and %d news items", len(papers), len(news))

    # 2.5. Enrich missing abstracts / direct news snippets before summarization
    enrich_paper_abstracts(papers, cfg)
    enrich_news_snippets(news, cfg)

    # 3. Summarize with Gemini 4 Hydrogen (or fallback)
    model_used, exec_summary, top_picks = summarize_with_gemini(
        combined,
        cfg,
        use_llm=not args.no_llm,
    )

    digest = DailyDigest(
        date=target_date.isoformat(),
        generated_at=now.isoformat(timespec="seconds"),
        model_used=model_used,
        executive_summary=exec_summary,
        top_picks=top_picks,
        papers=papers,
        news=news,
    )

    # 4. Save snapshot, update seen store, and build static HTML + RSS
    json_path = save_digest_json(digest, digests_dir)
    logger.info("Saved digest snapshot to %s", json_path)

    if not args.no_save_seen and combined:
        save_seen(
            seen_path,
            seen,
            combined,
            today=target_date,
            retention_days=cfg.limits.seen_retention_days,
        )
        logger.info("Updated seen store at %s", seen_path)

    written = build_site(cfg, digests_dir, docs_dir)
    logger.info(
        "Done! Open %s to preview today's digest (%d papers, %d news).",
        docs_dir / "index.html",
        len(papers),
        len(news),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
