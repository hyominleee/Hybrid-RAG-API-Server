# =========================
# 질의 응답 라우터
# RAG 파이프라인 질의(/rag-query) 및 내부 셀프 테스트 엔드포인트
# =========================
import re

from fastapi import APIRouter, HTTPException, Body
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage

import vectorstore as vs
from models import RAGRequest, AnswerResponse
from db import get_known_entities, direct_db_lookup
from llm import hf_generate_answer
from utils import (
    canonical_field_from_question,
    find_entity_in_question,
    parse_kv_block,
    extract_by_marker,
    looks_boilerplate,
)

router = APIRouter()


# =========================
# RAG 질의
# =========================
@router.post("/rag-query", response_model=AnswerResponse, summary="LLM + 벡터 DB 질의", tags=["질의 응답"])
async def rag_query(rag_request: RAGRequest = Body(...)):
    source = rag_request.source
    if source == "internal":
        if vs.VECTORSTORE_INTERNAL is None:
            raise HTTPException(400, "❗ 내부 벡터가 없습니다. /upload-dbtable 먼저 실행하세요.")
        vectorstore = vs.VECTORSTORE_INTERNAL
        llm = None
    elif source == "external":
        if vs.VECTORSTORE_EXTERNAL is None:
            raise HTTPException(400, "❗ 외부 벡터가 없습니다. /upload-topic 먼저 실행하세요.")
        vectorstore = vs.VECTORSTORE_EXTERNAL
        llm = ChatOpenAI(model="gpt-4o", temperature=0.3)
    elif source == "pdf":
        if vs.VECTORSTORE_PDF is None:
            raise HTTPException(400, "❗ PDF 벡터가 없습니다. /upload-paper 먼저 실행하세요.")
        vectorstore = vs.VECTORSTORE_PDF
        llm = ChatOpenAI(model="gpt-4o", temperature=0.3)
    else:
        raise HTTPException(400, "❗ source는 'internal' | 'external' | 'pdf' 중 하나여야 합니다.")

    top_k = max(5, (rag_request.top_k or 5))  # 최소 5개 보장 — 너무 적으면 컨텍스트 부족

    # ---------- PDF ----------
    if source == "pdf":
        docs_scores = vectorstore.similarity_search_with_score(rag_request.prompt, k=top_k)
        if not docs_scores:
            return AnswerResponse(prompt=rag_request.prompt, response="지식베이스에서 답을 찾을 수 없습니다.")

        # 거리 전략에 따라 관련 없는 문서를 동적으로 제거하는 적응형 필터
        strategy = getattr(vectorstore, "distance_strategy", None)
        name = (str(strategy) if strategy else "").upper()
        def adaptive_filter(ds):
            if "EUCLIDEAN" in name or "L2" in name or "COSINE" in name:
                top = min(float(s) for _, s in ds)
                cutoff = top + 0.12  # 최소 거리 기준으로 ±0.12 이내만 유지
                return [d for d, s in ds if float(s) <= cutoff]
            if "INNER" in name or "MAX_INNER_PRODUCT" in name:
                top = max(float(s) for _, s in ds)
                cutoff = top * 0.75  # 최고 점수의 75% 이상만 유지
                return [d for d, s in ds if float(s) >= cutoff]
            return [d for d, _ in ds]
        filtered_docs = adaptive_filter(docs_scores) or [d for d, _ in docs_scores]

        MAX_CONTEXT_CHARS = 2500  # GPT-4o 호출 비용 및 컨텍스트 품질 균형
        buf, total = [], 0
        for d in filtered_docs:
            pc = (getattr(d, "page_content", "") or "").strip()
            if not pc:
                continue
            if total + len(pc) > MAX_CONTEXT_CHARS:
                break
            buf.append(pc); total += len(pc)
        context = "\n\n".join(buf).strip()
        if not context:
            return AnswerResponse(prompt=rag_request.prompt, response="지식베이스에서 답을 찾을 수 없습니다.")

        full_prompt = (
            "당신은 주어진 문서만을 근거로 답변하는 문서 분석 전문가입니다.\n"
            "아래 [문서]에 명시된 내용만 사용하여 답해 주세요. 문서에 없는 내용은 절대 추론하거나 추측하지 마세요.\n\n"
            f"[문서]\n{context}\n\n"
            f"[질문]\n{rag_request.prompt}\n\n"
            "[답변 규칙]\n"
            "- 문서에 직접적인 근거가 있을 때만 한국어로 간결하게 답해 주세요.\n"
            "- 문서에 근거가 없거나 불충분하면 반드시 정확히 'N/A' 한 단어만 출력해 주세요.\n"
            "- 추측, 배경 설명, 부연은 포함하지 마세요."
        )
        raw = llm.invoke([HumanMessage(content=full_prompt)]).content.strip()
        answer = raw or "N/A"
        final = "지식베이스에서 답을 찾을 수 없습니다." if (final := answer.strip()).upper() == "N/A" else final
        return AnswerResponse(prompt=rag_request.prompt, response=final)

    # ---------- INTERNAL: 환각 억제 파이프라인 ----------
    if source == "internal":
        q = rag_request.prompt or ""
        entities = await get_known_entities()
        field = canonical_field_from_question(q)
        ent, etype = find_entity_in_question(q, entities)

        # 내부 스키마와 무관한 질의면 즉시 차단(환각 방지)
        if not field and not ent:
            return AnswerResponse(prompt=q, response="지식베이스에서 답을 찾을 수 없습니다.")

        # 1) 리트리버: fetch 확장 + MMR 1회 (스코어 임계 제거)
        fetch_k = max(top_k * 6, 32)  # MMR 후보풀 확보를 위해 top_k의 6배 이상 수집
        try:
            docs = [d for d, _ in vectorstore.similarity_search_with_score(q, k=fetch_k)]
        except Exception:
            docs = vectorstore.similarity_search(q, k=fetch_k)

        try:
            docs = vectorstore.max_marginal_relevance_search(q, k=min(len(docs), top_k), fetch_k=min(fetch_k, 48))
        except Exception:
            docs = docs[:top_k]

        # 2) 컨텍스트 구성
        MAX_CONTEXT_CHARS = 1200  # Qwen 0.5B 입력 한계를 고려한 내부 전용 상한값
        buf, total = [], 0
        for d in docs:
            pc = (getattr(d, "page_content", "") or "").strip()
            if not pc:
                continue
            take = min(len(pc), MAX_CONTEXT_CHARS - total)
            if take <= 0:
                break
            buf.append(pc[:take]); total += take
        context = "\n\n".join(buf).strip()

        # 3) 규칙추출: 엔티티+필드 동시 매칭
        def rule_answer(ctx: str, q: str) -> str | None:
            if not (ent and field):
                return None
            for block in re.split(r"\n\s*\n", ctx or ""):
                kv = parse_kv_block(block)
                if not kv:
                    continue
                # usecase/technology 모두 name 필드로 매칭
                if kv.get("name") and ent.lower() in kv.get("name", "").lower():
                    if field in kv:
                        return kv[field]
            return None

        rb = rule_answer(context, q)
        if rb:
            return AnswerResponse(prompt=q, response=rb)

        # 4) 규칙추출 실패 시: DB 직접 조회(fallback)
        if ent and field:
            looked = await direct_db_lookup(ent, etype, field)
            if looked is not None:
                return AnswerResponse(prompt=q, response=str(looked))

        # 5) LLM N/A 게이트
        if not context:
            return AnswerResponse(prompt=q, response="지식베이스에서 답을 찾을 수 없습니다.")
        entity_hint = f"찾는 대상: {ent} / 필요한 필드: {field}\n" if ent and field else ""
        full_prompt = (
            "아래 데이터에 있는 사실만 답해 주세요. 데이터에 없으면 N/A 라고만 써 주세요.\n\n"
            f"{entity_hint}"
            f"[데이터]\n{context}\n\n"
            f"[질문]\n{q}\n\n"
            "### ANSWER_START\n"
            "### ANSWER_END"
        )
        raw = hf_generate_answer(full_prompt, max_input_tokens=1536, max_new_tokens=72).strip()
        answer = extract_by_marker(raw) or "N/A"
        final = (answer or "").strip()
        if final.upper() == "N/A" or looks_boilerplate(final) or not final:
            final = "지식베이스에서 답을 찾을 수 없습니다."
        return AnswerResponse(prompt=q, response=final)

    # ---------- EXTERNAL ----------
    if source == "external":
        q = rag_request.prompt or ""
        has_korean = any('가' <= ch <= '힣' for ch in q)
        merged = []

        def limited_context(docs, limit_chars=4000):
            buf, total = [], 0
            for d in docs:
                pc = getattr(d, "page_content", "") or ""
                if not pc.strip():
                    continue
                if total + len(pc) > limit_chars:
                    break
                buf.append(pc); total += len(pc)
            return "\n\n".join(buf)

        docs1 = vectorstore.similarity_search(q, k=top_k)
        merged.extend(docs1)
        try:
            if has_korean:
                q_en = q  # TODO: 필요 시 번역
                docs2 = vectorstore.similarity_search(q_en, k=top_k)
                merged.extend(docs2)
        except Exception:
            pass

        seen, merged_uniq = set(), []
        for d in merged:
            key = getattr(d, "page_content", "")
            if key and key not in seen:
                seen.add(key); merged_uniq.append(d)

        if not merged_uniq:
            return AnswerResponse(prompt=q, response="웹 검색 기반 지식베이스에서 충분한 결과를 찾지 못했습니다. 키워드를 달리하여 다시 시도해 주십시오.")

        context = limited_context(merged_uniq, limit_chars=4000)
        if not context.strip():
            return AnswerResponse(prompt=q, response="웹 검색 기반 지식베이스에서 충분한 결과를 찾지 못했습니다. 키워드를 달리하여 다시 시도해 주십시오.")

        full_prompt = (
            "당신은 제공된 뉴스 기사만을 근거로 답변하는 정보 검색 전문가입니다.\n"
            "아래 [뉴스 컨텍스트]에 있는 내용만 사용하여 답해 주세요. 컨텍스트에 없는 내용은 절대 추측하지 마세요.\n\n"
            f"[뉴스 컨텍스트]\n{context}\n\n"
            f"[질문]\n{q}\n\n"
            "[답변 규칙]\n"
            "- 한국어로 간결하게 답해 주세요.\n"
            "- 각 문장 끝에 반드시 출처를 표기해 주세요. 출처는 컨텍스트의 title 값을 사용해 주세요(예: (출처: 제목)).\n"
            "- 컨텍스트에 충분한 근거가 없으면 '제공된 뉴스에서 해당 정보를 찾을 수 없습니다.'라고만 출력해 주세요.\n"
            "- 추측, 배경 설명, 부연은 포함하지 마세요."
        )
        raw = llm.invoke([HumanMessage(content=full_prompt)]).content.strip()
        answer = raw
        final = (answer or "").strip() or "웹 검색 기반 지식베이스에서 충분한 결과를 찾지 못했습니다. 키워드를 달리하여 다시 시도해 주십시오."
        return AnswerResponse(prompt=q, response=final)

    return AnswerResponse(prompt=rag_request.prompt, response="지원하지 않는 소스입니다.")


# =========================
# 내부 셀프 테스트 (환각 억제/정확도 확인)
# =========================
@router.get("/selftest-internal", summary="내부 파이프라인 셀프 테스트", tags=["내부 정보"])
async def selftest_internal():
    """
    내부 RAG 파이프라인의 환각 억제 동작을 자동으로 검증.
    1) customers 테이블 벡터화 (인덱스 없을 경우 자동 생성)
    2) 존재하는 사실 질의 → 정확한 값 반환 기대
    3) 존재하지 않는 필드 질의 → '지식베이스에서 답을 찾을 수 없습니다.' 기대
    4) 내부 스키마 무관 질의 → '지식베이스에서 답을 찾을 수 없습니다.' 기대
    """
    from routers.ingest import upload_db_table
    if vs.VECTORSTORE_INTERNAL is None:
        await upload_db_table(table="customers")

    q1 = "RLHF 설명?"
    a1 = (await rag_query(RAGRequest(prompt=q1, source="internal", top_k=5))).response
    q2 = "LoRA의 유스케이스는?"
    a2 = (await rag_query(RAGRequest(prompt=q2, source="internal", top_k=5))).response
    q3 = "Python은 몇 버전까지 있는지?"
    a3 = (await rag_query(RAGRequest(prompt=q3, source="internal", top_k=5))).response

    def ok_contains(ans: str, needle: str) -> bool:
        return needle.lower() in (ans or "").lower()

    return {
        "q_exist":           q1,
        "a_exist":           a1,
        "pass_exist":        ok_contains(a1, "인간 피드백"),
        "q_not_exist":       q2,
        "a_not_exist":       a2,
        "pass_not_exist":    ok_contains(a2, "지식베이스에서 답을 찾을 수 없습니다."),
        "q_out_of_schema":   q3,
        "a_out_of_schema":   a3,
        "pass_out_of_schema": ok_contains(a3, "지식베이스에서 답을 찾을 수 없습니다."),
        "note": "exist는 실제 값 반환, not_exist/out_of_schema는 '지식베이스에서 답을 찾을 수 없습니다.'가 기대 결과입니다.",
    }
