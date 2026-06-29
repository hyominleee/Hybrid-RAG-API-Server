# =========================
# Pydantic 요청/응답 모델
# RAG 질의 요청(RAGRequest)과 응답(AnswerResponse) 스키마 정의
# =========================
from pydantic import BaseModel, Field


class RAGRequest(BaseModel):
    prompt: str = Field(..., description="질문 프롬프트")
    source: str = Field(..., description="internal | external | pdf")
    top_k: int = Field(5, ge=1, description="검색할 결과 수")


class AnswerResponse(BaseModel):
    prompt: str
    response: str
