# 🧬 SynBio Daily

매일 아침 **합성생물학(Synthetic Biology) 최신 논문 & 업계 뉴스**를 자동 수집하고, **`gemini-4-hydrogen`** 모델로 한국어 요약·분류한 뒤 **GitHub Pages(정적 HTML) + RSS 피드**로 발행하는 자동화 파이프라인입니다.

---

## 주요 기능

- **다중 소스 자동 수집 & 자동 초록/본문 보강**
  - **논문**: **NCBI PubMed 공식 API (`edat` 등재일 기준 — My NCBI `'synthetic biology'` 알림과 동일, 직접 PubMed 링크 + 전체 초록)**, bioRxiv (`synthetic biology` 전수 + 유관 8개 분야 최대 1,200편 스캔), Europe PMC (*ACS Synth Biol*, *Metab Eng*, *Nat Chem Biol*, *Nat Biotechnol*, *Trends Biotechnol* 등 + *Nature/Science/Cell/NAR* 키워드), Nature Portfolio RSS (*Synthetic Biology*, *Nature Biotechnology*, *Nature Chemical Biology*, *Nature Methods*), arXiv (`q-bio.BM/MN/QM` + `cs.LG/cs.AI` Bio-AI 쿼리)
  - **뉴스**: SynBioBeta(Google News), MIT Technology Review Biotech, GEN, Labiotech.eu, MIT BioEng, Phys.org Biology, STAT News, Science News, ScienceDaily, **한국어 합성생물학/바이오파운드리 뉴스** (Google News KR · 바이오타임즈)
  - **보강 & 노이즈 제거**: 초록 없는 논문은 DOI로 Europe PMC·Crossref·페이지 메타에서 자동 보강, 임상 `cell-free DNA`·`Author Correction`·주가 찌라시(`Stocktwits`, `TradingView`, `[특징주]` 등) 자동 제외
- **중복 제거 & 관련도 스코어링**
  - `data/seen.json`으로 DOI 및 제목 지문 기반 중복 방지
  - 6대 핵심 분야(단백질 설계·Bio-AI, 유전체 편집·CRISPR, 대사공학·바이오파운드리, 무세포·DNA 합성·자동화, 치료제·진단·소재, 산업·투자·정책) 키워드 가중치 선별
- **`gemini-4-hydrogen` 한국어 요약 (`google-genai >= 2.34.0`)**
  - 1M 컨텍스트 배치 호출 + `thinking_level="LOW"`로 속도·비용 최적화
  - 오늘의 핵심 3줄 브리핑 + Top 3 Picks + 항목별 한국어 제목/요약/Why it matters/카테고리/중요도
  - `GEMINI_API_KEY` 미설정 또는 API 오류 시 원문 기반 자동 fallback
  - API 과부하(503 등)로 일부 항목이나 3줄 브리핑이 요약되지 못하면, 당일 이후 예약 실행이 `--repair`로 미요약 항목만 다시 요약하고 3줄 브리핑·Top Picks를 새로 만듭니다
- **GitHub Pages 정적 웹 뷰어 (`docs/`)**
  - `docs/index.html` (최신호), `docs/archive/YYYY-MM-DD.html` (날짜별 아카이브), `docs/feed.xml` (RSS 2.0)
  - 논문/뉴스/북마크 탭, 6대 카테고리 필터, 실시간 키워드 검색, 다크모드, 원문 Abstract 펼치기

---

## 빠른 시작 (로컬 테스트)

```bash
cd synbio-daily
uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt

# 1) API 키 없이 원문 기반 테스트 (data/seen.json 저장 생략)
PYTHONPATH=src .venv/bin/python -m synbio_daily --no-llm --no-save-seen

# 2) Gemini 4 Hydrogen 한국어 요약 테스트
export GEMINI_API_KEY="your-google-ai-studio-key"
PYTHONPATH=src .venv/bin/python -m synbio_daily --no-save-seen

# 3) 로컬 브라우저 미리보기
python3 -m http.server 8000 --directory docs
# -> http://localhost:8000 접속
```

디자인(HTML 템플릿)만 수정했을 때는 API를 다시 호출하지 않고 저장된 스냅샷(`data/digests/*.json`)에서 HTML/RSS만 즉시 다시 빌드할 수 있습니다:

```bash
PYTHONPATH=src .venv/bin/python -m synbio_daily --rebuild-only
```

Gemini 장애로 오늘 다이제스트 일부가 요약되지 않았다면, 새로 수집하지 않고 미요약 항목과 3줄 브리핑만 다시 생성할 수 있습니다 (`data/seen.json`은 바뀌지 않음):

```bash
PYTHONPATH=src .venv/bin/python -m synbio_daily --repair            # 오늘 날짜
PYTHONPATH=src .venv/bin/python -m synbio_daily --repair --date 2026-12-16
```

---

## GitHub Pages 자동 배포 설정 (3단계)

1. **Public GitHub 레포지토리 생성 후 푸시**
   ```bash
   git init
   git add .
   git commit -m "feat: initial SynBio Daily setup"
   gh repo create synbio-daily --public --source=. --push
   ```
2. **GitHub Pages 활성화**
   - 레포지토리 `Settings` → `Pages`
   - **Build and deployment** → Source: `Deploy from a branch`
   - Branch: `main` / Folder: `/docs` → `Save`
   - 1~2분 후 `https://<내-GitHub-아이디>.github.io/synbio-daily/` 에서 열립니다.
3. **`GEMINI_API_KEY` 등록 (한국어 요약 활성화)**
   - [Google AI Studio](https://aistudio.google.com/)에서 Gemini API 키 발급
   - 레포지토리 `Settings` → `Secrets and variables` → `Actions` → `New repository secret`
   - Name: `GEMINI_API_KEY` / Secret: 발급받은 키 붙여넣기
   - `Actions` 탭 → **Daily SynBio Digest** → `Run workflow` 또는 CLI/외부 크론의 `repository_dispatch`(`event_type: daily-digest`)로 즉시 실행 가능!
     ```bash
     # 수동 즉시 발행 (contents:write PAT 사용 가능)
     gh api repos/kfri-cjw/synbio-daily/dispatches -f event_type=daily-digest

     # 외부 크론 연동 시 (오늘 호가 이미 있으면 자동 스킵)
     gh api repos/kfri-cjw/synbio-daily/dispatches -f event_type=daily-digest -F client_payload[skip_if_exists]=true

     # Gemini 장애로 요약이 빠진 호만 다시 요약 (수집 없음; date 생략 시 오늘)
     # contents:write PAT로는 workflow_dispatch가 403이므로 repository_dispatch 사용
     gh api repos/kfri-cjw/synbio-daily/dispatches -f event_type=daily-digest -F client_payload[repair]=true
     gh api repos/kfri-cjw/synbio-daily/dispatches -f event_type=daily-digest -F client_payload[repair]=true -f client_payload[date]=2026-12-15
     # (actions 권한이 있는 토큰·웹 UI에서는) gh workflow run daily.yml -f repair=true -f date=2026-12-15
     ```
   - GitHub Actions 크론 지연에 대비해 매일 한국시간 `06:13`, `06:41`, `07:17`, `07:47`, `08:23`, `10:19` 총 6회 분산 예약되어 있으며, 당일 다이제스트가 발행되면 이후 시도는 3초 만에 자동 스킵됩니다. 단, Gemini가 일부 항목이나 3줄 브리핑을 요약하지 못한 호는 이후 시도가 `--repair`로 다시 요약합니다 (`src/synbio_daily/repair_check.py`가 판정).

---

## 커스터마이징

- 수집 소스, 키워드 가중치, 하루 최대 논문/뉴스 편수, 모델/추론 강도(`thinking_level`)는 모두 [`config.yaml`](config.yaml)에서 수정할 수 있습니다.
