# =========================
# 애플리케이션 진입점
# FastAPI 앱 생성, 미들웨어 설정, 라우터 등록, 서버 시작 이벤트 처리
# =========================
import os
from dotenv import load_dotenv
from huggingface_hub import login
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

load_dotenv()

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # macOS/Windows에서 Intel OpenMP 중복 로드 충돌 방지
login(os.environ["HUGGINGFACE_HUB_TOKEN"])

from db import init_db
from vectorstore import load_vectorstores
from routers import ingest, query

# =========================
# FastAPI
# =========================
app = FastAPI(
    title="Hybrid RAG API Server",
    description="내부/외부/PDF 벡터화 + LLM 질의 응답 (Internal은 SQLite 인메모리 시뮬레이션)",
    version="1.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup():
    await init_db()
    await load_vectorstores()


app.include_router(ingest.router)
app.include_router(query.router)
