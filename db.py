# =========================
# 내부 데이터베이스 (SQLite 인-메모리)
# 엔진 생성, 테이블 초기화, 샘플 데이터 적재, 엔티티 조회 유틸
# =========================
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy import text

# =========================
# 내부 DB: SQLite 인-메모리(공유)
# =========================
SQLITE_MEM_URL = "sqlite+aiosqlite:///file:internal_memdb?mode=memory&cache=shared&uri=true"
engine = create_async_engine(SQLITE_MEM_URL, future=True)


async def init_db():
    """서버 시작 시 테이블 생성 및 샘플 데이터 초기 적재."""
    async with engine.begin() as conn:
        await conn.execute(text("""
        CREATE TABLE IF NOT EXISTS ai_usecases (
            id      INTEGER PRIMARY KEY,
            name    TEXT,
            domain  TEXT,
            tech    TEXT,
            status  TEXT,
            note    TEXT
        )"""))
        await conn.execute(text("""
        CREATE TABLE IF NOT EXISTS ai_technologies (
            id          INTEGER PRIMARY KEY,
            name        TEXT,
            category    TEXT,
            description TEXT,
            difficulty  TEXT,
            note        TEXT
        )"""))

        res = await conn.execute(text("SELECT COUNT(*) FROM ai_usecases"))
        if (res.scalar() or 0) == 0:
            await conn.execute(text("""
                INSERT INTO ai_usecases (name, domain, tech, status, note) VALUES
                ('고객 서비스 챗봇',   '고객 서비스', 'RAG',              '상용화',     '대형 금융·커머스에서 널리 도입'),
                ('문서 자동 요약',     '업무 자동화', 'Fine-tuning',      '상용화',     '계약서·보고서 요약에 활용'),
                ('의료 진단 보조',     '의료',       'Multimodal',       '실증 단계',  'FDA 승인 절차 진행 중'),
                ('법률 문서 검토',     '법률',       'RAG',              '상용화',     '계약 리뷰 시간 70% 단축'),
                ('코드 자동 생성',     '개발',       'Fine-tuning',      '상용화',     'GitHub Copilot 등 상용화'),
                ('이상 거래 탐지',     '금융',       'Agent',            '상용화',     '실시간 사기 탐지에 적용'),
                ('개인화 추천',        '커머스',     'Embedding',        '상용화',     '구매 전환율 향상에 기여'),
                ('자율주행',          '모빌리티',    'Multimodal',       '실증 단계',  'Level 3 이상 상용화 진행 중'),
                ('교육 튜터링',        '교육',       'RAG',              '실증 단계',  '맞춤형 학습 경로 제공'),
                ('HR 채용 스크리닝',   '인사',       'Fine-tuning',      '상용화',     '이력서 분류 자동화'),
                ('제조 품질 검사',     '제조',       'Multimodal',       '상용화',     '불량 탐지 정확도 99% 이상'),
                ('뉴스 팩트체크',      '미디어',     'RAG',              '실증 단계',  '허위 정보 탐지 연구 단계'),
                ('신약 개발 보조',     '바이오',     'Agent',            '연구 단계',  '분자 구조 탐색 자동화'),
                ('콜센터 상담 분석',   '고객 서비스', 'Fine-tuning',      '상용화',     'VOC 분류·감성 분석'),
                ('스마트 검색',        '정보 검색',  'RAG',              '상용화',     '시맨틱 검색으로 정확도 향상')
            """))

        res2 = await conn.execute(text("SELECT COUNT(*) FROM ai_technologies"))
        if (res2.scalar() or 0) == 0:
            await conn.execute(text("""
                INSERT INTO ai_technologies (name, category, description, difficulty, note) VALUES
                ('RAG',                '추론',   '외부 지식베이스를 실시간 참조하는 생성 기법',       '중급', '환각 억제에 효과적'),
                ('Fine-tuning',        '학습',   '특정 도메인 데이터로 모델을 추가 학습',             '고급', '고품질 데이터셋 필수'),
                ('Prompt Engineering', '추론',   '프롬프트 설계로 LLM 출력 최적화',                 '초급', '빠른 적용 가능'),
                ('Vector DB',          '인프라', '임베딩 벡터를 저장·검색하는 데이터베이스',           '중급', 'FAISS, Pinecone 등'),
                ('Agent',              '추론',   '도구를 자율 호출하며 목표를 달성하는 시스템',        '고급', '오류 누적 관리 필요'),
                ('Embedding',          '표현',   '텍스트·이미지를 고차원 벡터로 변환',               '초급', '유사도 검색의 핵심'),
                ('Multimodal',         '추론',   '텍스트·이미지·음성 등 복합 입력 처리',             '고급', 'GPT-4V, Gemini 등'),
                ('RLHF',               '학습',   '인간 피드백으로 모델 선호도를 강화 학습',           '고급', 'ChatGPT 훈련에 활용'),
                ('Chain-of-Thought',   '추론',   '단계별 추론 과정을 유도하는 프롬프트 기법',         '초급', '복잡한 추론 성능 향상'),
                ('Quantization',       '최적화', '모델 가중치를 저정밀도로 압축해 경량화',            '중급', '엣지 디바이스 배포에 활용'),
                ('LoRA',               '학습',   '소수 파라미터만 학습하는 경량 Fine-tuning',        '중급', 'GPU 메모리 절약'),
                ('Knowledge Graph',    '인프라', '엔티티 간 관계를 그래프로 표현',                  '고급', 'RAG와 결합해 정확도 향상'),
                ('Semantic Search',    '검색',   '의미 기반 유사도로 문서를 검색',                  '초급', '키워드 검색 대비 정확도 높음'),
                ('Function Calling',   '추론',   'LLM이 외부 함수를 정의·호출하는 기능',            '중급', 'Agent 구현의 기반 기술'),
                ('Constitutional AI',  '학습',   '원칙 기반 자기 비평으로 안전성 강화',              '고급', 'Anthropic Claude 훈련 방식')
            """))


async def get_known_entities() -> dict:
    """DB에서 활용 사례명/기술명을 읽어 엔티티 사전을 반환."""
    usecase_names, tech_names = [], []
    async with engine.connect() as conn:
        rows = (await conn.execute(text("SELECT name FROM ai_usecases"))).fetchall()
        usecase_names = [r[0] for r in rows]
        rows = (await conn.execute(text("SELECT name FROM ai_technologies"))).fetchall()
        tech_names = [r[0] for r in rows]
    return {
        "usecase_names": usecase_names,
        "tech_names": tech_names,
        "all": usecase_names + tech_names,
    }


async def direct_db_lookup(entity: str, etype: str, field: str) -> str | None:
    """규칙 추출 실패 시 SQLite에서 엔티티와 필드를 직접 조회."""
    async with engine.connect() as conn:
        if etype == "usecase":
            row = (await conn.execute(
                text("SELECT name, domain, tech, status, note FROM ai_usecases WHERE lower(name)=lower(:n)"),
                {"n": entity},
            )).first()
            if row:
                return {"name": row[0], "domain": row[1], "tech": row[2], "status": row[3], "note": row[4]}.get(field)
        else:  # technology
            row = (await conn.execute(
                text("SELECT name, category, description, difficulty, note FROM ai_technologies WHERE lower(name)=lower(:n)"),
                {"n": entity},
            )).first()
            if row:
                return {"name": row[0], "category": row[1], "description": row[2], "difficulty": row[3], "note": row[4]}.get(field)
    return None


# =========================
# 샘플 데이터 참조
# =========================
#
# [ai_usecases]
# | id |       name        |    domain   |      tech      |   status   | note                          |
# | -: | ----------------- | ----------- | -------------- | ---------- | ----------------------------- |
# |  1 | 고객 서비스 챗봇   | 고객 서비스  | RAG            | 상용화     | 대형 금융·커머스에서 널리 도입  |
# |  2 | 문서 자동 요약     | 업무 자동화  | Fine-tuning    | 상용화     | 계약서·보고서 요약에 활용       |
# |  3 | 의료 진단 보조     | 의료         | Multimodal     | 실증 단계  | FDA 승인 절차 진행 중          |
# |  4 | 법률 문서 검토     | 법률         | RAG            | 상용화     | 계약 리뷰 시간 70% 단축        |
# |  5 | 코드 자동 생성     | 개발         | Fine-tuning    | 상용화     | GitHub Copilot 등 상용화      |
# |  6 | 이상 거래 탐지     | 금융         | Agent          | 상용화     | 실시간 사기 탐지에 적용        |
# |  7 | 개인화 추천        | 커머스        | Embedding      | 상용화     | 구매 전환율 향상에 기여        |
# |  8 | 자율주행           | 모빌리티      | Multimodal     | 실증 단계  | Level 3 이상 상용화 진행 중   |
# |  9 | 교육 튜터링        | 교육          | RAG            | 실증 단계  | 맞춤형 학습 경로 제공          |
# | 10 | HR 채용 스크리닝   | 인사          | Fine-tuning    | 상용화     | 이력서 분류 자동화             |
# | 11 | 제조 품질 검사     | 제조          | Multimodal     | 상용화     | 불량 탐지 정확도 99% 이상      |
# | 12 | 뉴스 팩트체크      | 미디어        | RAG            | 실증 단계  | 허위 정보 탐지 연구 단계       |
# | 13 | 신약 개발 보조     | 바이오        | Agent          | 연구 단계  | 분자 구조 탐색 자동화          |
# | 14 | 콜센터 상담 분석   | 고객 서비스   | Fine-tuning    | 상용화     | VOC 분류·감성 분석            |
# | 15 | 스마트 검색        | 정보 검색     | RAG            | 상용화     | 시맨틱 검색으로 정확도 향상    |
#
# [ai_technologies]
# | id |        name         | category |          description             | difficulty | note                          |
# | -: | ------------------- | -------- | -------------------------------- | ---------- | ----------------------------- |
# |  1 | RAG                 | 추론     | 외부 지식베이스를 실시간 참조하는 생성 기법   | 중급 | 환각 억제에 효과적             |
# |  2 | Fine-tuning         | 학습     | 특정 도메인 데이터로 모델을 추가 학습        | 고급 | 고품질 데이터셋 필수           |
# |  3 | Prompt Engineering  | 추론     | 프롬프트 설계로 LLM 출력 최적화            | 초급 | 빠른 적용 가능                |
# |  4 | Vector DB           | 인프라   | 임베딩 벡터를 저장·검색하는 데이터베이스      | 중급 | FAISS, Pinecone 등            |
# |  5 | Agent               | 추론     | 도구를 자율 호출하며 목표를 달성하는 시스템   | 고급 | 오류 누적 관리 필요           |
# |  6 | Embedding           | 표현     | 텍스트·이미지를 고차원 벡터로 변환           | 초급 | 유사도 검색의 핵심            |
# |  7 | Multimodal          | 추론     | 텍스트·이미지·음성 등 복합 입력 처리        | 고급 | GPT-4V, Gemini 등             |
# |  8 | RLHF                | 학습     | 인간 피드백으로 모델 선호도를 강화 학습       | 고급 | ChatGPT 훈련에 활용           |
# |  9 | Chain-of-Thought    | 추론     | 단계별 추론 과정을 유도하는 프롬프트 기법     | 초급 | 복잡한 추론 성능 향상         |
# | 10 | Quantization        | 최적화   | 모델 가중치를 저정밀도로 압축해 경량화        | 중급 | 엣지 디바이스 배포에 활용     |
# | 11 | LoRA                | 학습     | 소수 파라미터만 학습하는 경량 Fine-tuning   | 중급 | GPU 메모리 절약               |
# | 12 | Knowledge Graph     | 인프라   | 엔티티 간 관계를 그래프로 표현               | 고급 | RAG와 결합해 정확도 향상      |
# | 13 | Semantic Search     | 검색     | 의미 기반 유사도로 문서를 검색               | 초급 | 키워드 검색 대비 정확도 높음  |
# | 14 | Function Calling    | 추론     | LLM이 외부 함수를 정의·호출하는 기능         | 중급 | Agent 구현의 기반 기술        |
# | 15 | Constitutional AI   | 학습     | 원칙 기반 자기 비평으로 안전성 강화          | 고급 | Anthropic Claude 훈련 방식    |
