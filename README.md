# Hybrid RAG API Server

내부 DB, 외부 뉴스(SerpAPI Google 뉴스), PDF 세 가지 소스를 지원하는 Hybrid RAG(Retrieval-Augmented Generation) API 서버. 

---

## 목차

1. [아키텍처 개요](#아키텍처-개요)
2. [프로젝트 구조](#프로젝트-구조)
3. [소스별 파이프라인](#소스별-파이프라인)
4. [환경 설정](#환경-설정)
5. [서버 실행](#서버-실행)
6. [API 엔드포인트](#api-엔드포인트)
7. [사용 예시 (curl)](#사용-예시-curl)
8. [테스트 결과](#테스트-결과)

---

## 아키텍처 개요

```
질문(prompt)
    │
    ▼
┌─────────────────────────────────────────────────────────┐
│  source 분기                                             │
│                                                          │
│  internal ──► FAISS(BGE-M3) ──► 환각 억제 파이프라인     │
│                                  └─► Qwen1.5-0.5B(CPU)  │
│                                                          │
│  external ──► FAISS(OpenAI) ──► GPT-4o                  │
│  (SerpAPI Google 뉴스)                                   │
│                                                          │
│  pdf      ──► FAISS(OpenAI) ──► GPT-4o                  │
└─────────────────────────────────────────────────────────┘
    │
    ▼
응답(response)
```

### 내부 소스 환각 억제 파이프라인

```
질문
 │
 ├─ 1. 엔티티/필드 추출  (find_entity_in_question + canonical_field_from_question)
 │        │
 │        └─ 엔티티·필드 미검출 → 즉시 "지식베이스에서 답을 찾을 수 없습니다." 반환
 │
 ├─ 2. 벡터 검색         (similarity_search + MMR)
 │
 ├─ 3. 규칙 추출 (KV 블록 파싱 → 엔티티·필드 직접 매칭)
 │        │
 │        └─ 매칭 성공 → 즉시 값 반환
 │
 ├─ 4. DB 직접 조회 (SQLite fallback)
 │        │
 │        └─ 조회 성공 → 즉시 값 반환
 │
 └─ 5. LLM N/A 게이트  (Qwen1.5-0.5B)
          │
          └─ N/A 또는 보일러플레이트 → "지식베이스에서 답을 찾을 수 없습니다." 반환
```

---

## 프로젝트 구조

```
12/
├── main.py              # FastAPI 앱 생성, 미들웨어, 라우터 등록, startup 이벤트
├── db.py                # SQLite in-memory 엔진, 테이블 초기화, 샘플 데이터, 엔티티 조회
├── llm.py               # Qwen1.5-0.5B-Chat 로드, BAAI/bge-m3 임베딩
├── models.py            # RAGRequest / AnswerResponse Pydantic 모델
├── utils.py             # 필드 별칭 사전, 엔티티/필드 추출, KV 파싱, 마커 추출
├── vectorstore.py       # FAISS 전역 인덱스 보관 및 서버 시작 시 디스크 로드
├── routers/
│   ├── __init__.py
│   ├── ingest.py        # /upload-paper, /db-tables, /upload-dbtable, /upload-topic
│   └── query.py         # /rag-query, /selftest-internal
├── faiss_db/
│   ├── internal/        # BGE-M3 기반 내부 인덱스 (SQLite 데이터)
│   ├── external/        # OpenAI 기반 외부 인덱스 (SerpAPI Google 뉴스)
│   └── pdf/             # OpenAI 기반 PDF 인덱스
├── hf_models/           # Hugging Face 모델 캐시 (BGE-M3, Qwen)
└── .env                 # API 키 (아래 환경 설정 참고)
```

---

## 소스별 파이프라인

| 항목 | `internal` | `external` | `pdf` |
|---|---|---|---|
| 데이터 소스 | SQLite in-memory (ai_usecases, ai_technologies) | SerpAPI Google 뉴스 | PDF 파일 업로드 |
| 임베딩 모델 | BAAI/bge-m3 (로컬 CPU) | OpenAI Embeddings | OpenAI Embeddings |
| LLM | Qwen1.5-0.5B-Chat (로컬 CPU) | GPT-4o | GPT-4o |
| 인덱스 저장 경로 | `faiss_db/internal/` | `faiss_db/external/` | `faiss_db/pdf/` |
| 환각 억제 | 5단계 파이프라인 (규칙추출 → DB조회 → LLM N/A 게이트) | 프롬프트 규칙 (컨텍스트 외 N/A) | 프롬프트 규칙 (컨텍스트 외 N/A) |
| 청크 크기 | 150자 / overlap 20 | 500자 / overlap 80 | 1000자 / overlap 100 |
| 컨텍스트 상한 | 1,200자 (Qwen 입력 한계) | 4,000자 | 2,500자 |


---

## 내부 DB 샘플 데이터

### ai_usecases (15행)

| id | name | domain | tech | status | note |
|---|---|---|---|---|---|
| 1 | 고객 서비스 챗봇 | 고객 서비스 | RAG | 상용화 | 대형 금융·커머스에서 널리 도입 |
| 2 | 문서 자동 요약 | 업무 자동화 | Fine-tuning | 상용화 | 계약서·보고서 요약에 활용 |
| 3 | 의료 진단 보조 | 의료 | Multimodal | 실증 단계 | FDA 승인 절차 진행 중 |
| 4 | 법률 문서 검토 | 법률 | RAG | 상용화 | 계약 리뷰 시간 70% 단축 |
| 5 | 코드 자동 생성 | 개발 | Fine-tuning | 상용화 | GitHub Copilot 등 상용화 |
| 6 | 이상 거래 탐지 | 금융 | Agent | 상용화 | 실시간 사기 탐지에 적용 |
| 7 | 개인화 추천 | 커머스 | Embedding | 상용화 | 구매 전환율 향상에 기여 |
| 8 | 자율주행 | 모빌리티 | Multimodal | 실증 단계 | Level 3 이상 상용화 진행 중 |
| 9 | 교육 튜터링 | 교육 | RAG | 실증 단계 | 맞춤형 학습 경로 제공 |
| 10 | HR 채용 스크리닝 | 인사 | Fine-tuning | 상용화 | 이력서 분류 자동화 |
| 11 | 제조 품질 검사 | 제조 | Multimodal | 상용화 | 불량 탐지 정확도 99% 이상 |
| 12 | 뉴스 팩트체크 | 미디어 | RAG | 실증 단계 | 허위 정보 탐지 연구 단계 |
| 13 | 신약 개발 보조 | 바이오 | Agent | 연구 단계 | 분자 구조 탐색 자동화 |
| 14 | 콜센터 상담 분석 | 고객 서비스 | Fine-tuning | 상용화 | VOC 분류·감성 분석 |
| 15 | 스마트 검색 | 정보 검색 | RAG | 상용화 | 시맨틱 검색으로 정확도 향상 |

### ai_technologies (15행)

| id | name | category | description | difficulty | note |
|---|---|---|---|---|---|
| 1 | RAG | 추론 | 외부 지식베이스를 실시간 참조하는 생성 기법 | 중급 | 환각 억제에 효과적 |
| 2 | Fine-tuning | 학습 | 특정 도메인 데이터로 모델을 추가 학습 | 고급 | 고품질 데이터셋 필수 |
| 3 | Prompt Engineering | 추론 | 프롬프트 설계로 LLM 출력 최적화 | 초급 | 빠른 적용 가능 |
| 4 | Vector DB | 인프라 | 임베딩 벡터를 저장·검색하는 데이터베이스 | 중급 | FAISS, Pinecone 등 |
| 5 | Agent | 추론 | 도구를 자율 호출하며 목표를 달성하는 시스템 | 고급 | 오류 누적 관리 필요 |
| 6 | Embedding | 표현 | 텍스트·이미지를 고차원 벡터로 변환 | 초급 | 유사도 검색의 핵심 |
| 7 | Multimodal | 추론 | 텍스트·이미지·음성 등 복합 입력 처리 | 고급 | GPT-4V, Gemini 등 |
| 8 | RLHF | 학습 | 인간 피드백으로 모델 선호도를 강화 학습 | 고급 | ChatGPT 훈련에 활용 |
| 9 | Chain-of-Thought | 추론 | 단계별 추론 과정을 유도하는 프롬프트 기법 | 초급 | 복잡한 추론 성능 향상 |
| 10 | Quantization | 최적화 | 모델 가중치를 저정밀도로 압축해 경량화 | 중급 | 엣지 디바이스 배포에 활용 |
| 11 | LoRA | 학습 | 소수 파라미터만 학습하는 경량 Fine-tuning | 중급 | GPU 메모리 절약 |
| 12 | Knowledge Graph | 인프라 | 엔티티 간 관계를 그래프로 표현 | 고급 | RAG와 결합해 정확도 향상 |
| 13 | Semantic Search | 검색 | 의미 기반 유사도로 문서를 검색 | 초급 | 키워드 검색 대비 정확도 높음 |
| 14 | Function Calling | 추론 | LLM이 외부 함수를 정의·호출하는 기능 | 중급 | Agent 구현의 기반 기술 |
| 15 | Constitutional AI | 학습 | 원칙 기반 자기 비평으로 안전성 강화 | 고급 | Anthropic Claude 훈련 방식 |

---

## 환경 설정

`.env` 파일을 프로젝트 루트에 생성한다.

```dotenv
OPENAI_API_KEY=sk-...
HUGGINGFACE_HUB_TOKEN=hf_...
SERPAPI_KEY=...
```

| 키 | 용도 |
|---|---|
| `OPENAI_API_KEY` | OpenAI Embeddings (external/pdf) + GPT-4o 질의 |
| `HUGGINGFACE_HUB_TOKEN` | Qwen / BGE-M3 모델 다운로드 인증 |
| `SERPAPI_KEY` | SerpAPI Google 뉴스 검색 (serpapi.com에서 발급) |

---

## 서버 실행

```bash
# 가상환경 활성화
source .venv/bin/activate

# 서버 시작 (hot-reload 포함)
uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

서버가 시작되면 `startup` 이벤트가 실행되어:
1. SQLite in-memory DB 초기화 및 샘플 데이터 적재
2. `faiss_db/` 내 저장된 인덱스 자동 로드 (없으면 스킵)

Swagger UI: `http://127.0.0.1:8000/docs`

---

## API 엔드포인트

### 인덱싱

| Method | Path | 설명 |
|---|---|---|
| `GET` | `/db-tables` | SQLite 테이블 목록 조회 |
| `POST` | `/upload-dbtable?table={name}` | DB 테이블 → 내부 벡터 인덱스 생성 |
| `POST` | `/upload-topic?topic={keyword}` | SerpAPI Google 뉴스 수집 → 외부 벡터 인덱스 생성 |
| `POST` | `/upload-paper` | PDF 업로드 → PDF 벡터 인덱스 생성 |

### 질의

| Method | Path | 설명 |
|---|---|---|
| `POST` | `/rag-query` | RAG 질의 응답 (source: internal \| external \| pdf) |
| `GET` | `/selftest-internal` | 내부 파이프라인 환각 억제 자동 검증 |

#### `/rag-query` 요청 바디

```json
{
  "prompt": "질문 텍스트",
  "source": "internal",
  "top_k": 5
}
```

---

## 사용 예시 (curl)

### Internal

```bash
# 1) 테이블 벡터화
curl -X POST "http://localhost:8000/upload-dbtable?table=ai_usecases"
curl -X POST "http://localhost:8000/upload-dbtable?table=ai_technologies"

# 2) 질의
curl -X POST "http://localhost:8000/rag-query" \
  -H "Content-Type: application/json" \
  -d '{"prompt": "RLHF 설명?", "source": "internal", "top_k": 5}'

# 3) 셀프테스트
curl "http://localhost:8000/selftest-internal"
```

### External

```bash
# 1) 뉴스 수집 (영문 키워드 권장, 한글은 URL 인코딩 필요)
curl -X POST "http://localhost:8000/upload-topic?topic=multiagent"

# 2) 질의
curl -X POST "http://localhost:8000/rag-query" \
  -H "Content-Type: application/json" \
  -d '{"prompt": "What is Google DeepMind doing for multi-agent AI safety?", "source": "external", "top_k": 5}'
```

### PDF

```bash
# 1) PDF 업로드
curl -X POST "http://localhost:8000/upload-paper" \
  -F "file=@/path/to/document.pdf"

# 2) 질의
curl -X POST "http://localhost:8000/rag-query" \
  -H "Content-Type: application/json" \
  -d '{"prompt": "멀티 에이전트 시스템이 효과적인 경우는?", "source": "pdf", "top_k": 5}'
```

---

## 테스트 결과

### Internal RAG

**인덱싱**

| 엔드포인트 | 결과 |
|---|---|
| `POST /upload-dbtable?table=ai_usecases` | ✅ 15행 벡터화 완료 |
| `POST /upload-dbtable?table=ai_technologies` | ✅ 15행 벡터화 완료 |

**RAG 질의**

| 질문 | 응답 | 판정 |
|---|---|---|
| RAG의 난이도는? | 중급 | ✅ |
| 법률 문서 검토의 도입 현황은? | 상용화 | ✅ |
| 의료 진단 보조의 적용 기술은? | Multimodal | ✅ |

**셀프테스트 (`GET /selftest-internal`)**

| 케이스 | 질문 | 응답 | pass |
|---|---|---|---|
| 존재하는 사실 | RLHF 설명? | 인간 피드백으로 모델 선호도를 강화 학습 | ✅ |
| 없는 필드 | LoRA의 유스케이스는? | 지식베이스에서 답을 찾을 수 없습니다. | ✅ |
| 도메인 외 | Python은 몇 버전까지 있는지? | 지식베이스에서 답을 찾을 수 없습니다. | ✅ |

### External RAG

검색 키워드: `multiagent` (SerpAPI Google 뉴스)

**인덱싱**

| 단계 | 결과 |
|---|---|
| `POST /upload-topic?topic=multiagent` | ✅ 뉴스 10건 수집 · 벡터화 완료 |

수집된 뉴스 샘플:
- *Investing in multi-agent AI safety research*
- *Will Shared Memory Become the Missing Link for Enterprise-Scale Multi-Agent AI?*
- *Stanford's DeLM cuts multi-agent task costs 50% — without a central orchestrator*

**RAG 질의**

| 질문 | 응답 | 판정 |
|---|---|---|
| What is Google DeepMind doing for multi-agent AI safety? | "Google DeepMind는 다중 에이전트 AI 안전성을 강화하기 위해 최대 1천만 달러의 기술 연구 자금을 제공하고 있습니다 (출처: Investing in multi-agent AI safety research)." | ✅ |
| Stanford DeLM multi-agent research | "Stanford의 DeLM은 중앙 통제자 없이 AI 에이전트들이 협력할 수 있도록 하여 다중 에이전트 추론 비용을 50% 절감합니다 (출처: Stanford's DeLM cuts multi-agent task costs 50% — without a central orchestrator)." | ✅ |
| What are the latest trends in multi-agent AI? | "제공된 뉴스에서 해당 정보를 찾을 수 없습니다." — ✅ 의도된 거절 (단편적 스니펫만으로 트렌드 종합 불가) | ✅ |

> 구체적인 사실 질문(회사명·연구명·수치 포함)에서 정확한 답변과 출처를 반환합니다.  
> 한글 URL 파라미터는 반드시 percent-encoding 적용 필요. 예) `인공지능` → `%EC%9D%B8%EA%B3%B5%EC%A7%80%EB%8A%A5`

### PDF RAG

테스트 파일: `How_and_when_to_build_multi-agent_systems.pdf` (5페이지, 한국어 번역본)

| 단계 | 결과 |
|---|---|
| `POST /upload-paper` | ✅ 5개 청크 벡터화 완료 |
| 질의: 성능 평가 방법은? | 작은 샘플 신속 평가·수정, LLM 기반 자동 채점, 인간 직접 테스트 | ✅ |
| 질의: 멀티 에이전트 시스템이 효과적인 경우는? | 병렬 탐색 작업, Context Window 초과 규모, 경제적 타당성 작업 | ✅ |
| 질의: Context engineering이란? | Karpathy 정의 포함 답변 | ✅ |

### 버그 수정 이력

| 버그 | 원인 | 수정 위치 |
|---|---|---|
| 엔티티 식별자 내 별칭 문자열이 필드명으로 오인됨 | `canonical_field_from_question()`이 식별자 내부 부분 문자열까지 매칭 | `utils.py` — 워드 바운더리 정규식 추가 (`(?<![a-z0-9\-])`) |
| curl 한글 URL 파라미터 `"Invalid HTTP request received."` | 터미널에서 한글이 raw bytes로 전송됨 | curl 호출 시 percent-encoding 사용 |
| PDF 질의 전체 N/A 반환 | pypdf가 특정 폰트에서 영문 단어 중간에 공백 삽입 (`"Anthr opic"`, `"mul ti"`) → GPT-4o가 컨텍스트를 판독 불가로 판단 | `routers/ingest.py` — `_clean_pdf_text()` 전처리 함수 추가 |
| External/PDF RAG 질의 전체 N/A 반환 | GPT-4o 프롬프트 말미의 `### ANSWER_START / ### ANSWER_END` 마커를 모델이 "이미 닫힌 답변 섹션"으로 해석, 무조건 "해당 정보 없음" 반환 | `routers/query.py` — external·pdf 프롬프트에서 마커 제거, `answer = raw` 직접 사용 |
