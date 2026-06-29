# =========================
# 벡터 스토어 관리
# FAISS 전역 인덱스 보관 및 서버 시작 시 디스크에서 로드
# =========================
import os
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from llm import bge_embedder

# =========================
# 전역 벡터 스토어
# =========================
VECTORSTORE_INTERNAL = None
VECTORSTORE_EXTERNAL = None
VECTORSTORE_PDF = None


async def load_vectorstores():
    """서버 시작 시 faiss_db/ 에 저장된 인덱스를 전역 변수에 로드."""
    global VECTORSTORE_INTERNAL, VECTORSTORE_EXTERNAL, VECTORSTORE_PDF

    internal_path = "faiss_db/internal"
    if os.path.exists(f"{internal_path}/index.faiss") and os.path.exists(f"{internal_path}/index.pkl"):
        VECTORSTORE_INTERNAL = FAISS.load_local(
            internal_path,
            embeddings=bge_embedder,
            allow_dangerous_deserialization=True,
        )
        print("✅ VECTORSTORE_INTERNAL 로드 완료")
    else:
        print("ℹ️ 내부 벡터 인덱스가 아직 없습니다. /upload-dbtable 로 생성하세요.")

    external_path = "faiss_db/external"
    if os.path.exists(f"{external_path}/index.faiss") and os.path.exists(f"{external_path}/index.pkl"):
        VECTORSTORE_EXTERNAL = FAISS.load_local(
            external_path,
            embeddings=OpenAIEmbeddings(),
            allow_dangerous_deserialization=True,
        )
        print("✅ VECTORSTORE_EXTERNAL 로드 완료")
    else:
        print("ℹ️ 외부 벡터 인덱스가 아직 없습니다. /upload-topic 으로 생성하세요.")

    pdf_path = "faiss_db/pdf"
    if os.path.exists(f"{pdf_path}/index.faiss") and os.path.exists(f"{pdf_path}/index.pkl"):
        VECTORSTORE_PDF = FAISS.load_local(
            pdf_path,
            embeddings=OpenAIEmbeddings(),
            allow_dangerous_deserialization=True,
        )
        print("✅ VECTORSTORE_PDF 로드 완료")
    else:
        print("ℹ️ PDF 벡터 인덱스가 아직 없습니다. /upload-paper 로 생성하세요.")
