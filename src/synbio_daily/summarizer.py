"""Korean summarization, categorization, and daily highlight generation using Gemini 4 Hydrogen."""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Literal, NamedTuple

from pydantic import BaseModel, Field

from .config import AppConfig
from .models import DailyDigest, FeedItem, HighlightPick
from .repair_check import overview_is_fallback

logger = logging.getLogger(__name__)

VALID_CATEGORY_IDS = (
    "protein-bio-ai",
    "genome-crispr",
    "metabolic-eng",
    "cell-free-tools",
    "therapeutics-app",
    "industry-policy",
)

CategoryLiteral = Literal[
    "protein-bio-ai",
    "genome-crispr",
    "metabolic-eng",
    "cell-free-tools",
    "therapeutics-app",
    "industry-policy",
]


class SummarizedItemOutput(BaseModel):
    item_id: str = Field(..., description="Exact item_id from the input list")
    ko_title: str = Field(..., description="Natural Korean translation of the title")
    ko_summary: str = Field(
        ...,
        description="Concise 2-3 sentence Korean summary covering background, method/news, and key result",
    )
    why_it_matters: str = Field(
        ...,
        description="One short Korean sentence explaining why synthetic biology researchers or practitioners should care",
    )
    category: CategoryLiteral
    tags: list[str] = Field(..., description="2 to 4 short technical tags (English or Korean)")
    importance: int = Field(..., ge=1, le=5, description="1=minor, 3=solid daily update, 5=major breakthrough")


class BatchSummaryResponse(BaseModel):
    items: list[SummarizedItemOutput]


class TopPickOutput(BaseModel):
    item_id: str
    reason: str = Field(..., description="One crisp Korean sentence explaining why this is a Top Pick")


class DailyOverviewResponse(BaseModel):
    executive_summary: list[str] = Field(
        ...,
        description="Exactly 3 concise Korean bullet points summarizing today's synthetic biology landscape",
    )
    top_picks: list[TopPickOutput] = Field(
        ...,
        description="Up to 3 most notable items of the day (mix of papers and news if available)",
    )


_FALLBACK_RULES: list[tuple[str, tuple[str, ...]]] = [
    (
        "protein-bio-ai",
        (
            "protein design",
            "de novo protein",
            "alphafold",
            "rfdiffusion",
            "esm",
            "protein language model",
            "protein engineering",
            "enzyme engineering",
            "directed evolution",
            "generative biology",
            "biocatalysis",
            "structure prediction",
            "binder",
            "antibody design",
            "단백질 설계",
            "단백질 공학",
            "효소 공학",
        ),
    ),
    (
        "genome-crispr",
        (
            "crispr",
            "cas9",
            "cas12",
            "cas13",
            "prime editing",
            "base editing",
            "gene editing",
            "genome engineering",
            "genetic circuit",
            "gene circuit",
            "synthetic genome",
            "promoter",
            "riboswitch",
            "rna switch",
            "transcriptional",
            "optogenetics",
            "transposase",
            "recombinase",
            "유전자편집",
            "유전자 편집",
            "유전자가위",
            "크리스퍼",
            "합성유전체",
        ),
    ),
    (
        "metabolic-eng",
        (
            "metabolic engineering",
            "pathway engineering",
            "fermentation",
            "biomanufacturing",
            "biofoundry",
            "strain engineering",
            "bioreactor",
            "microbial chassis",
            "saccharomyces",
            "yeast",
            "e. coli",
            "biosynthesis",
            "biosynthetic",
            "bioproduction",
            "대사공학",
            "바이오파운드리",
            "바이오제조",
            "정밀발효",
        ),
    ),
    (
        "cell-free-tools",
        (
            "cell-free system",
            "cell-free synthesis",
            "cell-free protein",
            "cell-free expression",
            "cell-free transcription",
            "dna synthesis",
            "enzymatic dna",
            "biosensor",
            "minimal cell",
            "synthetic cell",
            "lab automation",
            "self-driving lab",
            "microfluidic",
            "high-throughput",
            "biocomputing",
            "xenobiology",
            "genetic code expansion",
            "무세포",
            "인공세포",
        ),
    ),
    (
        "therapeutics-app",
        (
            "car-t",
            "cell therapy",
            "gene therapy",
            "mrna",
            "lipid nanoparticle",
            "therapeutic",
            "diagnostic",
            "vaccine",
            "phage",
            "microbiome",
            "living material",
            "biomaterial",
            "clinical trial",
            "cancer",
        ),
    ),
]


def classify_fallback(item: FeedItem) -> str:
    """Deterministic keyword-based category fallback when LLM is unavailable."""
    haystack = f"{item.title} {item.abstract} {item.source}".lower()
    if item.kind == "news" and any(
        w in haystack for w in ("funding", "raises", "million", "billion", "ipo", "fda", "policy", "biosecurity", "startup", "acquisition", "partnership")
    ):
        return "industry-policy"
    for cat_id, terms in _FALLBACK_RULES:
        if any(term in haystack for term in terms):
            return cat_id
    return "industry-policy" if item.kind == "news" else "genome-crispr"


def apply_fallback_enrichment(
    items: list[FeedItem],
) -> tuple[list[str], list[HighlightPick]]:
    """Populate categories, tags, and a clean summary without LLM calls."""
    for item in items:
        item.category = classify_fallback(item)
        if not item.tags:
            item.tags = item.matched_keywords[:3] or [item.source.split("·")[0].strip()]
        # Scale relevance_score to 1..5 importance
        if item.relevance_score >= 14:
            item.importance = 5
        elif item.relevance_score >= 9:
            item.importance = 4
        elif item.relevance_score >= 5:
            item.importance = 3
        else:
            item.importance = 2
        item.summarized_by_llm = False

    paper_cnt = sum(1 for i in items if i.kind == "paper")
    news_cnt = sum(1 for i in items if i.kind == "news")
    summary = [
        f"오늘 총 {len(items)}건(논문 {paper_cnt}편 · 뉴스 {news_cnt}건)의 합성생물학 피드가 수집되었습니다.",
        "GEMINI_API_KEY가 설정되지 않았거나 --no-llm 모드로 실행되어 원문 제목·초록 기반으로 표시됩니다.",
        "GitHub Secrets에 GEMINI_API_KEY를 등록하면 gemini-4-hydrogen 모델이 매일 한국어 3줄 요약과 핵심 인사이트를 자동 생성합니다.",
    ]

    sorted_items = sorted(items, key=lambda x: x.relevance_score, reverse=True)
    picks = [
        HighlightPick(
            item_id=item.id,
            title=item.ko_title or item.title,
            reason=f"{item.source} · 키워드 관련도 점수 {item.relevance_score:.1f}",
        )
        for item in sorted_items[:3]
    ]
    return summary, picks


class SummaryResult(NamedTuple):
    """What the summarization stage decided for a digest's header section."""

    model_used: str
    executive_summary: list[str]
    top_picks: list[HighlightPick]
    overview_fallback: bool


# Waits between attempts of one Gemini call. "503 high demand" spikes outlast a few
# seconds, so back off harder than the old 2s/4s.
_RETRY_WAITS_SEC = (10, 30)
# The overview call gets its own short budget so it still runs after a slow stage 1.
_OVERVIEW_BUDGET_SEC = 300


def _call_gemini_structured(
    client,
    cfg: AppConfig,
    prompt: str,
    response_schema: type[BaseModel],
    max_retries: int = 3,
    deadline: float | None = None,
):
    """Call Gemini 4 Hydrogen with structured JSON output, retrying with backoff.

    `deadline` is a time.monotonic() value: no attempt or wait starts after it.
    """
    from google.genai import types

    config = types.GenerateContentConfig(
        thinking_config=types.ThinkingConfig(
            thinking_level=cfg.llm.thinking_level,
        ),
        temperature=cfg.llm.temperature,
        max_output_tokens=cfg.llm.max_output_tokens,
        response_mime_type="application/json",
        response_schema=response_schema,
    )

    last_err: Exception | None = None
    attempts = 0
    for attempt in range(1, max_retries + 1):
        if deadline is not None and time.monotonic() >= deadline:
            break
        attempts = attempt
        try:
            response = client.models.generate_content(
                model=cfg.llm.model,
                contents=prompt,
                config=config,
            )
            if response.parsed is not None:
                return response.parsed
            if response.text:
                return response_schema.model_validate_json(response.text)
            raise ValueError("Empty response from Gemini API")
        except Exception as exc:
            last_err = exc
            if attempt == max_retries:
                logger.warning("Gemini API call failed (attempt %d/%d): %s", attempt, max_retries, exc)
                break
            wait_sec = _RETRY_WAITS_SEC[min(attempt, len(_RETRY_WAITS_SEC)) - 1]
            if deadline is not None and time.monotonic() + wait_sec >= deadline:
                logger.warning(
                    "Gemini API call failed (attempt %d/%d): %s. LLM time budget exhausted; not retrying.",
                    attempt,
                    max_retries,
                    exc,
                )
                break
            logger.warning(
                "Gemini API call failed (attempt %d/%d): %s. Retrying in %ds...",
                attempt,
                max_retries,
                exc,
                wait_sec,
            )
            time.sleep(wait_sec)
    if last_err is None:
        raise TimeoutError("LLM time budget exhausted before Gemini could be called")
    raise RuntimeError(f"Gemini API failed after {attempts} attempt(s): {last_err}")


def _new_gemini_client(cfg: AppConfig, use_llm: bool):
    """Return (client, "") when Gemini can be used, else (None, fallback label for model_used)."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not use_llm or not api_key:
        reason = "--no-llm flag" if not use_llm else "GEMINI_API_KEY not set"
        logger.info("Skipping Gemini summarization (%s); applying fallback enrichment.", reason)
        return None, "fallback (no-llm)"
    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        logger.error("google-genai is not installed: %s", exc)
        return None, "fallback (sdk-missing)"
    # HttpOptions.timeout is in milliseconds; the SDK also sends it to the server as X-Server-Timeout
    http_options = types.HttpOptions(timeout=cfg.llm.request_timeout_sec * 1000)
    return genai.Client(api_key=api_key, http_options=http_options), ""


def _summarize_batches(client, cfg: AppConfig, items: list[FeedItem], deadline: float) -> int:
    """Summarize `items` in place, batch by batch. Returns how many items Gemini summarized."""
    cat_desc = "\n".join(
        f'- "{c.id}": {c.label} ({c.ko_label})' for c in cfg.categories
    )
    items_by_id = {item.id: item for item in items}
    batch_size = max(1, cfg.llm.batch_size)
    summarized_count = 0

    for start in range(0, len(items), batch_size):
        if time.monotonic() >= deadline:
            logger.error(
                "LLM time budget (%ds) exhausted; items %d-%d keep fallback text.",
                cfg.llm.time_budget_sec,
                start + 1,
                len(items),
            )
            break
        batch = items[start : start + batch_size]
        payload = [
            {
                "item_id": it.id,
                "kind": it.kind,
                "source": it.source,
                "published_date": it.published_date,
                "title": it.title,
                "abstract": it.abstract[:1400] if it.abstract else "(본문/초록 없음 — 제목과 출처 기반으로 핵심 맥락만 간결히 정리하고, 추측은 피하세요)",
            }
            for it in batch
        ]
        prompt = f"""당신은 합성생물학(Synthetic Biology) 전문 리서치 에디터입니다.
아래 논문(paper)과 뉴스(news) 항목들을 분석하여 한국 연구자/실무자가 아침에 5분 만에 훑어볼 수 있도록 정확하고 간결하게 한국어로 요약해 주세요.

[규칙]
1. 각 항목의 `item_id`를 정확히 그대로 반환하세요.
2. `ko_title`: 자연스러운 한국어 제목(원문이 이미 한국어면 다듬기만 하고 중복 번역하지 마세요). CRISPR, RFdiffusion, biofoundry, cell-free 같은 핵심 영문 전문용어는 억지 번역하지 말고 그대로 병기하세요.
3. `ko_summary`: 2~3문장 한국어 요약. 논문은 [연구 목적/방법/핵심 성과], 뉴스는 [핵심 사실/배경/의미]가 드러나게 작성하세요. 초록이 비어 있는 뉴스는 제목에 없는 내용을 지어내지 말고 간결히 1~2문장으로 정리하세요.
4. `why_it_matters`: 합성생물학 관점에서 왜 주목할 만한지 한 문장.
5. `category`: 반드시 아래 6개 ID 중 가장 적합한 하나를 선택하세요:
{cat_desc}
6. `tags`: 핵심 기술/키워드 태그 2~4개.
7. `importance`: 1~5 정수 (5: 분야 판도를 바꿀 주요 연구/대형 뉴스, 4: 주목할 만한 성과, 3: 표준 일간 업데이트, 2: 보조적 소식).

[입력 항목 JSON]
{json.dumps(payload, ensure_ascii=False)}
"""
        try:
            result: BatchSummaryResponse = _call_gemini_structured(
                client, cfg, prompt, BatchSummaryResponse, deadline=deadline
            )
            for out in result.items:
                target = items_by_id.get(out.item_id)
                if not target:
                    continue
                target.ko_title = out.ko_title.strip()
                target.ko_summary = out.ko_summary.strip()
                target.why_it_matters = out.why_it_matters.strip()
                target.category = out.category
                target.tags = [t.strip() for t in out.tags if t.strip()][:4]
                target.importance = out.importance
                target.summarized_by_llm = True
                summarized_count += 1
            logger.info(
                "Summarized batch %d-%d (%d items) with %s",
                start + 1,
                start + len(batch),
                len(result.items),
                cfg.llm.model,
            )
        except Exception as exc:
            logger.error("Batch %d summarization failed, keeping fallback: %s", start, exc)
    return summarized_count


def _generate_overview(
    client, cfg: AppConfig, items: list[FeedItem]
) -> tuple[list[str], list[HighlightPick]] | None:
    """Stage 2: Gemini-written 3 bullets + Top 3 across all items, or None if that fails."""
    items_by_id = {item.id: item for item in items}
    overview_input = [
        {
            "item_id": it.id,
            "kind": it.kind,
            "source": it.source,
            "category": it.category,
            "importance": it.importance,
            "ko_title": it.ko_title or it.title,
            "ko_summary": it.ko_summary or it.abstract[:220],
        }
        for it in items
    ]
    overview_prompt = f"""당신은 합성생물학 데일리 뉴스레터 편집장입니다.
오늘 수집·요약된 아래 항목들을 바탕으로:
1. `executive_summary`: 오늘 합성생물학 분야의 핵심 흐름을 짚어주는 간결한 한국어 불릿 3개.
2. `top_picks`: 오늘 가장 먼저 읽어볼 만한 Top 3 항목(`item_id`와 1문장 선정 이유). 가능하면 논문과 뉴스가 균형 있게 포함되거나 가장 임팩트가 큰 항목을 고르세요.

[오늘의 항목 목록]
{json.dumps(overview_input, ensure_ascii=False)}
"""
    try:
        overview: DailyOverviewResponse = _call_gemini_structured(
            client,
            cfg,
            overview_prompt,
            DailyOverviewResponse,
            deadline=time.monotonic() + _OVERVIEW_BUDGET_SEC,
        )
    except Exception as exc:
        logger.warning("Executive overview generation failed, using heuristic top picks: %s", exc)
        return None

    picks: list[HighlightPick] = []
    for p in overview.top_picks[:3]:
        matched = items_by_id.get(p.item_id)
        if matched:
            picks.append(
                HighlightPick(
                    item_id=matched.id,
                    title=matched.ko_title or matched.title,
                    reason=p.reason.strip(),
                )
            )
    exec_summary = [s.strip() for s in overview.executive_summary if s.strip()][:3]
    if not exec_summary:
        logger.warning("Gemini returned an empty executive summary; using heuristic overview.")
        return None
    return exec_summary, picks


def _heuristic_overview(items: list[FeedItem]) -> tuple[list[str], list[HighlightPick]]:
    """Status bullets + provisional Top 3 when Gemini could not write the overview."""
    total = len(items)
    done = sum(1 for it in items if it.summarized_by_llm)
    paper_cnt = sum(1 for it in items if it.kind == "paper")
    news_cnt = total - paper_cnt
    if done < total:
        summary = [
            f"Gemini API 일시 장애(과부하)로 오늘 수집된 {total}건(논문 {paper_cnt}편 · 뉴스 {news_cnt}건) 중 {done}건만 한국어로 요약되었습니다.",
            "요약되지 않은 항목은 원문 제목과 초록으로 표시되며, 이후 예약 실행에서 다시 요약을 시도합니다.",
        ]
    else:
        summary = [
            f"오늘 수집된 {total}건(논문 {paper_cnt}편 · 뉴스 {news_cnt}건)은 모두 한국어로 요약되었지만, 오늘의 흐름 요약은 Gemini API 일시 장애로 만들지 못했습니다.",
            "흐름 요약과 Top Picks는 이후 예약 실행에서 다시 생성을 시도합니다.",
        ]
    summary.append(
        "아래 Top Picks는 Gemini 요약이 끝난 항목 중 중요도 순으로 임시 선정했습니다."
        if done
        else "아래 Top Picks는 키워드 관련도 점수 순으로 임시 선정했습니다."
    )
    # Unsummarized items carry a keyword-score importance, so they must not outrank summarized ones.
    ranked = sorted(
        items,
        key=lambda x: (x.summarized_by_llm, x.importance, x.relevance_score),
        reverse=True,
    )
    picks = [
        HighlightPick(
            item_id=it.id,
            title=it.ko_title or it.title,
            reason=it.why_it_matters or f"{it.source} · 키워드 관련도 점수 {it.relevance_score:.1f}",
        )
        for it in ranked[:3]
    ]
    return summary, picks


def summarize_with_gemini(
    items: list[FeedItem],
    cfg: AppConfig,
    use_llm: bool = True,
) -> SummaryResult:
    """Enrich items in-place with Korean summaries via Gemini 4 Hydrogen, with graceful fallback."""
    if not items:
        return SummaryResult(
            "none",
            ["오늘은 새로 수집된 합성생물학 논문이나 뉴스가 없습니다."],
            [],
            False,
        )

    client, fallback_label = _new_gemini_client(cfg, use_llm)
    # Every item gets fallback defaults first, in case the LLM fails or omits an item
    summary, picks = apply_fallback_enrichment(items)
    if client is None:
        return SummaryResult(fallback_label, summary, picks, False)

    deadline = time.monotonic() + cfg.llm.time_budget_sec
    summarized_count = _summarize_batches(client, cfg, items, deadline)
    if summarized_count == 0:
        summary, picks = _heuristic_overview(items)
        return SummaryResult(f"fallback ({cfg.llm.model} error)", summary, picks, True)

    overview = _generate_overview(client, cfg, items)
    if overview is not None:
        return SummaryResult(cfg.llm.model, overview[0], overview[1], False)
    summary, picks = _heuristic_overview(items)
    return SummaryResult(cfg.llm.model, summary, picks, True)


def repair_with_gemini(
    digest: DailyDigest,
    cfg: AppConfig,
    use_llm: bool = True,
) -> SummaryResult | None:
    """Retry Gemini for items an earlier run left unsummarized, then refresh the overview.

    Items Gemini already summarized are left as they are. Returns None when nothing
    improved, so the caller can leave the saved digest untouched.
    """
    items = digest.all_items
    pending = [it for it in items if not it.summarized_by_llm]
    overview_fallback = overview_is_fallback(digest.model_dump())
    if not pending and not overview_fallback:
        logger.info("Digest %s is fully summarized; nothing to repair.", digest.date)
        return None

    client, _ = _new_gemini_client(cfg, use_llm)
    if client is None:
        return None

    newly = 0
    if pending:
        logger.info(
            "Re-summarizing %d/%d items that have no Gemini summary yet.",
            len(pending),
            len(items),
        )
        newly = _summarize_batches(
            client, cfg, pending, time.monotonic() + cfg.llm.time_budget_sec
        )
    if newly == 0 and not overview_fallback:
        return None
    if not any(it.summarized_by_llm for it in items):
        return None

    overview = _generate_overview(client, cfg, items)
    if overview is not None:
        return SummaryResult(cfg.llm.model, overview[0], overview[1], False)
    if newly == 0:
        return None
    if not overview_fallback:
        # Keep the earlier Gemini overview; only refresh pick titles that were untranslated.
        by_id = {it.id: it for it in items}
        picks = [
            p.model_copy(update={"title": by_id[p.item_id].ko_title or p.title})
            if p.item_id in by_id
            else p
            for p in digest.top_picks
        ]
        return SummaryResult(
            digest.model_used or cfg.llm.model, digest.executive_summary, picks, False
        )
    summary, picks = _heuristic_overview(items)
    return SummaryResult(cfg.llm.model, summary, picks, True)
