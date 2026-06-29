# =========================
# 데이터 인덱싱 라우터
# PDF 업로드, DB 테이블 벡터화, 네이버 뉴스 수집 엔드포인트
# =========================
import os
import re
import tempfile
import aiohttp

from fastapi import APIRouter, UploadFile, File, HTTPException, Query
from fastapi.responses import JSONResponse
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from pypdf import PdfReader
from sqlalchemy import text

import vectorstore as vs
from db import engine
from llm import bge_embedder

router = APIRouter()


def _clean_pdf_text(text: str) -> str:
    """pypdf가 만드는 문자 간 잉여 공백을 제거.
    ASCII 알파벳 사이의 단일 공백은 붙이고(예: 'mul ti' → 'multi'),
    그 외 다중 공백은 단일 공백으로 축약한다."""
    # 영문 알파벳 사이의 단일 공백 제거 ('Ho w' → 'How')
    text = re.sub(r'(?<=[A-Za-z]) (?=[A-Za-z])', '', text)
    # 줄 바꿈 주변의 공백 정리
    text = re.sub(r' {2,}', ' ', text)
    return text


def load_paper(file_path: str) -> str:
    """PDF 파일에서 텍스트를 추출해 반환."""
    reader = PdfReader(file_path)
    raw = "\n".join([p.extract_text() for p in reader.pages if p.extract_text()])
    return _clean_pdf_text(raw)


# =========================
# PDF 업로드/벡터화 (OpenAI 임베딩)
# =========================
@router.post("/upload-paper", summary="PDF 업로드 및 벡터화", tags=["PDF 처리"])
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="PDF 파일만 허용됩니다.")
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(await file.read())
            tmp_path = tmp.name

        paper_text = load_paper(tmp_path)
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
        docs = splitter.create_documents([paper_text])

        vs.VECTORSTORE_PDF = FAISS.from_documents(docs, embedding=OpenAIEmbeddings())

        os.makedirs("faiss_db/pdf", exist_ok=True)
        vs.VECTORSTORE_PDF.save_local("faiss_db/pdf")

        return JSONResponse(content={"message": f"{len(docs)}개의 PDF 문서 벡터화 및 저장 완료"})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# =========================
# 내부 DB 테이블 목록 (SQLite)
# =========================
@router.get("/db-tables", summary="내부 DB 테이블 목록 조회 (SQLite in-memory)", tags=["내부 정보"])
async def list_tables():
    async with engine.connect() as conn:
        q = text("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")
        rows = (await conn.execute(q)).fetchall()
        return JSONResponse(content={"tables": [r[0] for r in rows]})


# =========================
# 내부 테이블 → 벡터 DB (BGE 임베딩)
# =========================
@router.post("/upload-dbtable", summary="DB 테이블 → 내부 벡터 DB(시뮬레이션)", tags=["내부 정보"])
async def upload_db_table(table: str = Query(..., description="벡터화할 테이블 이름")):
    try:
        if not re.fullmatch(r"[A-Za-z0-9_]+", table):
            raise HTTPException(status_code=400, detail="허용되지 않는 테이블 이름입니다.")

        async with engine.connect() as conn:
            result = await conn.execute(text(f'SELECT * FROM "{table}"'))
            rows = result.mappings().all()

        if not rows:
            return {"message": f"{table} 테이블에 데이터가 없습니다.", "docs": 0}

        # 행 → 텍스트 (KV 포맷)
        texts = ["\n".join(f"{k}: {v}" for k, v in row.items()) for row in rows]

        splitter = RecursiveCharacterTextSplitter(chunk_size=150, chunk_overlap=20)
        docs = splitter.create_documents(texts)

        vs.VECTORSTORE_INTERNAL = FAISS.from_documents(docs, embedding=bge_embedder)

        save_path = "faiss_db/internal"
        os.makedirs(save_path, exist_ok=True)
        vs.VECTORSTORE_INTERNAL.save_local(save_path)

        return {
            "message": f"{table} 테이블에서 {len(docs)}개 청크 벡터화 및 저장 완료",
            "rows_loaded": len(rows),
            "docs": len(docs),
            "path": save_path,
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# =========================
# 외부(웹) → 벡터화 (SerpAPI Google 뉴스 + OpenAI 임베딩)
# =========================
@router.post("/upload-topic", summary="웹 검색 → 외부 벡터 DB", tags=["외부 정보"])
async def upload_topic(topic: str = Query(..., description="검색할 주제")):
    try:
        SERPAPI_KEY = os.getenv("SERPAPI_KEY", "")
        if not SERPAPI_KEY:
            raise HTTPException(status_code=500, detail="SERPAPI_KEY가 설정되지 않았습니다.")

        # SerpAPI Google 뉴스 검색 (tbm=nws), 1회 요청당 최대 20건
        async with aiohttp.ClientSession() as session:
            params = {
                "q": topic,
                "tbm": "nws",
                "num": 20,
                "api_key": SERPAPI_KEY,
            }
            async with session.get("https://serpapi.com/search.json", params=params) as resp:
                resp.raise_for_status()
                data = await resp.json()

        items = [
            {
                "title":       it.get("title", ""),
                "link":        it.get("link", ""),
                "description": it.get("snippet", ""),
            }
            for it in data.get("news_results", [])
        ]

        if not items:
            return {"message": "검색 결과가 없습니다.", "collected": 0}

        texts = [
            f"title: {it['title']}\nlink: {it['link']}\ndesc: {it['description']}"
            for it in items
        ]
        texts = [t[:3000] for t in texts]  # 청크 분할 전 단일 문서 최대 길이 제한

        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=80)
        docs = splitter.create_documents(texts)
        if not docs:
            return {"message": "벡터화할 문서가 없습니다.", "collected": len(items)}

        vs.VECTORSTORE_EXTERNAL = FAISS.from_documents(docs, embedding=OpenAIEmbeddings())

        save_path = "faiss_db/external"
        os.makedirs(save_path, exist_ok=True)
        vs.VECTORSTORE_EXTERNAL.save_local(save_path)

        return {
            "message": f"{len(docs)}개의 웹 문서(청크) 벡터화 및 저장 완료",
            "collected": len(items),
            "sample_titles": [it["title"] for it in items[:3]],
        }

    except aiohttp.ClientResponseError as e:
        raise HTTPException(status_code=e.status, detail=f"SerpAPI 오류: {e.message}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
