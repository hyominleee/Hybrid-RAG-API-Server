# =========================
# 공통 유틸리티
# 필드 별칭 사전, 엔티티/필드 추출, KV 파싱, 마커 추출, 보일러플레이트 감지
# =========================
import re

# =========================
# 필드 별칭 사전 (환각 억제 핵심)
# =========================
FIELD_ALIASES = {
    "name":        ["name", "이름", "기술명", "사례명"],
    "domain":      ["domain", "도메인", "분야", "적용 분야"],
    "tech":        ["tech", "기술", "적용 기술", "활용 기술"],
    "status":      ["status", "현황", "도입 현황", "도입 상태", "단계"],
    "category":    ["category", "카테고리", "분류", "유형"],
    "description": ["description", "설명", "개요"],
    "difficulty":  ["difficulty", "난이도", "수준"],
    "note":        ["note", "메모", "비고", "특이사항"],
}


def canonical_field_from_question(q: str) -> str | None:
    """질문 텍스트에서 FIELD_ALIASES 기준으로 필드명을 추출.
    별칭이 식별자(SKU-007 등) 내부에 포함된 경우는 제외한다."""
    nq = (q or "").lower()
    for key, aliases in FIELD_ALIASES.items():
        for a in aliases:
            # 앞뒤가 영문·숫자·하이픈이 아닌 경우만 독립 토큰으로 인정
            # (한국어 조사는 별칭 뒤에 붙어도 허용 — 예: "가격은", "세그먼트가")
            pattern = r'(?<![a-z0-9\-])' + re.escape(a.lower()) + r'(?![a-z0-9\-])'
            if re.search(pattern, nq):
                return key
    return None


def parse_kv_block(text_block: str) -> dict:
    """'key: value' 형식의 텍스트 블록을 파싱해 정규화된 딕셔너리로 반환."""
    kv = {}
    for line in (text_block or "").splitlines():
        m = re.match(r"\s*([A-Za-z가-힣0-9_]+)\s*:\s*(.*)\s*$", line)
        if not m:
            continue
        k = m.group(1).strip().lower()
        v = m.group(2).strip()
        # FIELD_ALIASES 기준으로 키 정규화
        for canon, aliases in FIELD_ALIASES.items():
            if k == canon or k in [a.lower() for a in aliases]:
                k = canon
                break
        kv[k] = v
    return kv


def find_entity_in_question(q: str, entities: dict) -> tuple[str | None, str | None]:
    """질문에 등장하는 엔티티와 타입(usecase|technology)을 추정."""
    nq = (q or "").lower()
    for name in entities.get("usecase_names", []):
        if name and name.lower() in nq:
            return name, "usecase"
    for name in entities.get("tech_names", []):
        if name and name.lower() in nq:
            return name, "technology"
    return None, None


def extract_by_marker(text: str,
                      start: str = "### ANSWER_START",
                      end: str = "### ANSWER_END") -> str | None:
    """LLM 출력에서 ANSWER_START/END 마커 사이의 텍스트를 추출."""
    i = text.find(start)
    if i == -1:
        return None
    j = text.find(end, i + len(start))
    if j == -1:
        return None
    return text[i + len(start): j].strip()


def looks_boilerplate(s: str) -> bool:
    """LLM이 실제 답변 대신 안내 문구를 출력했는지 감지."""
    if not s:
        return True
    for p in (r"도와드릴 수 있", r"어떻게.*도와", r"무엇.*원하시", r"As an AI", r"I'm an AI", r"assist you"):
        if re.search(p, s, flags=re.IGNORECASE):
            return True
    return False
