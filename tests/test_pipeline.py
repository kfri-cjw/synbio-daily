"""Automated tests for SynBio Daily pipeline (dedup, scoring, Gemini Hydrogen payload, HTML/RSS build)."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from synbio_daily.builder import build_site, save_digest_json
from synbio_daily.config import load_config
from synbio_daily.fetchers.papers import parse_pubmed_xml
from synbio_daily.filter import load_seen, save_seen, score_and_select
from synbio_daily.main import _merge_items
from synbio_daily.models import DailyDigest, FeedItem
from synbio_daily.summarizer import (
    BatchSummaryResponse,
    DailyOverviewResponse,
    SummarizedItemOutput,
    TopPickOutput,
    summarize_with_gemini,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_config_defaults():
    cfg = load_config(PROJECT_ROOT / "config.yaml")
    assert cfg.llm.model == "gemini-4-hydrogen"
    assert cfg.llm.thinking_level == "LOW"
    assert len(cfg.categories) == 6
    assert cfg.sources.biorxiv.max_pages >= 12
    assert "cs.LG" in cfg.sources.arxiv.bioai_query
    assert len(cfg.sources.paper_rss_feeds) >= 4
    assert "stocktwits" in cfg.keywords.exclude_sources


def test_filter_scoring_and_dedup(tmp_path: Path):
    cfg = load_config(PROJECT_ROOT / "config.yaml")
    items = [
        FeedItem(
            id="doi:10.1101/2026.01.01",
            kind="paper",
            title="De novo protein design for cell-free biosensors in synthetic biology",
            url="https://www.biorxiv.org/content/10.1101/2026.01.01v1",
            source="bioRxiv · Synthetic Biology",
            published_date="2026-12-08",
            abstract="We demonstrate a cell-free biosensor built with de novo protein design.",
            relevance_score=6.0,
        ),
        FeedItem(
            id="url:duplicate-title",
            kind="paper",
            title="De novo protein design for cell-free biosensors in synthetic biology!",
            url="https://example.org/dup",
            source="Other",
            published_date="2026-12-08",
            abstract="Duplicate title across another feed.",
            relevance_score=2.0,
        ),
        FeedItem(
            id="url:offtopic",
            kind="news",
            title="Quarterly real estate market outlook",
            url="https://example.org/realestate",
            source="Generic News",
            published_date="2026-12-08",
            abstract="Housing prices shifted slightly in Q4.",
            relevance_score=0.0,
        ),
        FeedItem(
            id="url:cfdna-oncology",
            kind="paper",
            title="Cell-free DNA methylation in lung cancer liquid biopsy",
            url="https://example.org/cfdna",
            source="Clinical Oncology",
            published_date="2026-12-08",
            abstract="Serum cell-free DNA methylation biomarker for lung cancer.",
            relevance_score=4.0,
        ),
        FeedItem(
            id="url:stock-spam",
            kind="news",
            title="ARK Invest buys CRISPR biotech stock",
            url="https://example.org/stock",
            source="Stocktwits",
            published_date="2026-12-08",
            abstract="CRISPR stock surges.",
            relevance_score=5.0,
        ),
        FeedItem(
            id="url:kr-stock-spam",
            kind="news",
            title="[특징주] 합성생물학 관련주 장중 급등",
            url="https://example.org/kr-stock",
            source="바이오타임즈",
            published_date="2026-12-08",
            abstract="합성생물학 기대감에 강세.",
            relevance_score=5.0,
        ),
        FeedItem(
            id="url:kr-real-synbio",
            kind="news",
            title="국내 연구팀, AI 바이오파운드리로 고효율 효소 개발",
            url="https://example.org/kr-synbio",
            source="바이오스펙테이터",
            published_date="2026-12-08",
            abstract="합성생물학을 활용한 자동화 균주 개발 성과.",
            relevance_score=2.0,
        ),
    ]

    seen_path = tmp_path / "seen.json"
    selected = score_and_select(items, cfg, seen={}, max_items=10, min_score=2.0)
    ids = [s.id for s in selected]
    assert ids == ["doi:10.1101/2026.01.01", "url:kr-real-synbio"]
    assert selected[0].relevance_score > 15.0
    assert "바이오파운드리" in selected[1].matched_keywords

    # After saving to seen.json, both items (including Korean title fingerprint) should be filtered out
    save_seen(seen_path, {}, selected, today=date(2026, 12, 8))
    seen_reloaded = load_seen(seen_path)
    second_pass = score_and_select(items, cfg, seen=seen_reloaded, max_items=10, min_score=2.0)
    assert second_pass == []


def test_gemini_hydrogen_summarizer_config_and_output(monkeypatch):
    cfg = load_config(PROJECT_ROOT / "config.yaml")
    monkeypatch.setenv("GEMINI_API_KEY", "test-fake-key")

    item = FeedItem(
        id="doi:10.1101/2026.12.08.999999",
        kind="paper",
        title="Automated biofoundry workflow for high-throughput CRISPR metabolic engineering",
        url="https://www.biorxiv.org/content/10.1101/2026.12.08.999999v1",
        source="bioRxiv · Synthetic Biology",
        published_date="2026-12-08",
        abstract="We build a closed-loop biofoundry combining CRISPR and metabolic engineering.",
        relevance_score=14.0,
    )

    batch_resp = BatchSummaryResponse(
        items=[
            SummarizedItemOutput(
                item_id=item.id,
                ko_title="고처리량 CRISPR 대사공학을 위한 자동화 바이오파운드리 워크플로우",
                ko_summary="자동화 바이오파운드리와 CRISPR 기반 대사공학을 결합해 균주 최적화 속도를 높인 연구입니다.",
                why_it_matters="폐루프 자동화가 균주 개발 주기를 단축하는 실전 사례입니다.",
                category="metabolic-eng",
                tags=["Biofoundry", "CRISPR", "Metabolic Engineering"],
                importance=5,
            )
        ]
    )
    overview_resp = DailyOverviewResponse(
        executive_summary=[
            "바이오파운드리 자동화와 CRISPR 대사공학 결합이 가속화되고 있습니다.",
            "단백질 설계와 세포외 시스템의 응용 범위가 넓어졌습니다.",
            "합성생물학 산업계의 실증 사례가 꾸준히 발표되고 있습니다.",
        ],
        top_picks=[TopPickOutput(item_id=item.id, reason="자동화 바이오파운드리 핵심 논문입니다.")],
    )

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = [
        SimpleNamespace(parsed=batch_resp, text=None),
        SimpleNamespace(parsed=overview_resp, text=None),
    ]

    with patch("google.genai.Client", return_value=mock_client):
        model_used, exec_summary, picks = summarize_with_gemini([item], cfg, use_llm=True)

    assert model_used == "gemini-4-hydrogen"
    assert item.summarized_by_llm is True
    assert item.category == "metabolic-eng"
    assert item.importance == 5
    assert len(exec_summary) == 3
    assert len(picks) == 1

    # Verify exact Gemini 4 Hydrogen config (thinking_level="LOW", no thinking_budget)
    first_call = mock_client.models.generate_content.call_args_list[0]
    assert first_call.kwargs["model"] == "gemini-4-hydrogen"
    gen_cfg = first_call.kwargs["config"]
    assert gen_cfg.thinking_config.thinking_level.value == "LOW"
    assert gen_cfg.thinking_config.thinking_budget is None


def test_build_site_outputs_valid_html_and_rss(tmp_path: Path):
    cfg = load_config(PROJECT_ROOT / "config.yaml")
    digest = DailyDigest(
        date="2026-12-08",
        generated_at="2026-12-08T07:00:00+09:00",
        model_used="gemini-4-hydrogen",
        executive_summary=["요약 1", "요약 2", "요약 3"],
        papers=[
            FeedItem(
                id="doi:10.1021/acssynbio.test",
                kind="paper",
                title="Synthetic gene circuit with & special <chars>",
                ko_title="특수문자 <테스트> 유전자 회로",
                ko_summary="유전자 회로 설계 요약입니다.",
                why_it_matters="중요한 이유입니다.",
                url="https://doi.org/10.1021/acssynbio.test",
                source="ACS Synth Biol",
                published_date="2026-12-08",
                category="genome-crispr",
                tags=["CRISPR", "Circuit"],
                importance=4,
                summarized_by_llm=True,
            )
        ],
        news=[],
    )

    digests_dir = tmp_path / "data" / "digests"
    docs_dir = tmp_path / "docs"
    save_digest_json(digest, digests_dir)
    written = build_site(cfg, digests_dir, docs_dir)

    assert (docs_dir / "index.html").exists()
    assert (docs_dir / "archive" / "2026-12-08.html").exists()
    assert (docs_dir / "feed.xml").exists()
    assert (docs_dir / ".nojekyll").exists()
    assert len(written) == 3

    # Verify RSS XML is strictly well-formed
    tree = ET.parse(docs_dir / "feed.xml")
    root = tree.getroot()
    assert root.tag == "rss"
    items = root.findall("./channel/item")
    assert len(items) == 1
    assert "특수문자" in (items[0].findtext("title") or "")


def test_same_day_merge_preserves_existing_and_dedups():
    p1 = FeedItem(
        id="doi:10.1101/one",
        kind="paper",
        title="Existing Paper One",
        url="https://example.org/1",
        source="bioRxiv",
        published_date="2026-12-08",
        ko_title="기존 논문 1",
        summarized_by_llm=True,
    )
    p1_dup = FeedItem(
        id="url:dup-title",
        kind="paper",
        title="Existing Paper One!",
        url="https://example.org/1-dup",
        source="Other",
        published_date="2026-12-08",
    )
    p2 = FeedItem(
        id="doi:10.1101/two",
        kind="paper",
        title="New Paper Two",
        url="https://example.org/2",
        source="ACS Synth Biol",
        published_date="2026-12-08",
    )
    merged = _merge_items([p1], [p1_dup, p2])
    assert [m.id for m in merged] == ["doi:10.1101/one", "doi:10.1101/two"]
    assert merged[0].ko_title == "기존 논문 1"


def test_parse_pubmed_xml():
    sample_xml = """<?xml version="1.0"?>
    <PubmedArticleSet>
      <PubmedArticle>
        <MedlineCitation>
          <PMID>43147257</PMID>
          <Article>
            <Journal>
              <ISOAbbreviation>ACS Synth Biol</ISOAbbreviation>
            </Journal>
            <ArticleTitle>Synthetic biology engineering of <i>E. coli</i> chassis.</ArticleTitle>
            <Abstract>
              <AbstractText Label="BACKGROUND">Synthetic biology enables modular chassis design.</AbstractText>
              <AbstractText Label="RESULTS">We achieved 5-fold higher yield.</AbstractText>
            </Abstract>
            <AuthorList>
              <Author><LastName>Kim</LastName><Initials>JW</Initials></Author>
              <Author><LastName>Lee</LastName><Initials>SH</Initials></Author>
            </AuthorList>
          </Article>
        </MedlineCitation>
        <PubmedData>
          <History>
            <PubMedPubDate PubStatus="entrez">
              <Year>2026</Year><Month>12</Month><Day>07</Day>
            </PubMedPubDate>
          </History>
          <ArticleIdList>
            <ArticleId IdType="doi">10.1021/acssynbio.6c00001</ArticleId>
          </ArticleIdList>
        </PubmedData>
      </PubmedArticle>
    </PubmedArticleSet>
    """
    items = parse_pubmed_xml(sample_xml, {"43147257": 5.5}, fallback_date=date(2026, 12, 8))
    assert len(items) == 1
    it = items[0]
    assert it.id == "doi:10.1021/acssynbio.6c00001"
    assert it.url == "https://pubmed.ncbi.nlm.nih.gov/43147257/"
    assert it.source == "PubMed · ACS Synth Biol"
    assert it.published_date == "2026-12-07"
    assert "E. coli" in it.title
    assert "BACKGROUND:" in it.abstract and "5-fold higher yield" in it.abstract
    assert it.authors == "Kim JW, Lee SH"
    assert it.relevance_score == 5.5
