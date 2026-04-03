import os
from fastapi import APIRouter, UploadFile, File, HTTPException
from app.core.config import DOCS_DIR
from app.schemas.chat_schema import ChatRequest, SearchResponse, AskRequest
from app.services.rag_service import RAGService

router = APIRouter(prefix="/chat", tags=["chat"])
rag_service = RAGService()


@router.get("/ping")
def ping():
    return {"message": "chat router ok"}


@router.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in [".txt", ".pdf"]:
        raise HTTPException(status_code=400, detail="只支持上传 txt 或 pdf 文件。")

    save_path = os.path.join(DOCS_DIR, file.filename)

    with open(save_path, "wb") as f:
        content = await file.read()
        f.write(content)

    return {
        "message": "文件上传成功",
        "file_name": file.filename,
        "save_path": save_path
    }


@router.post("/ingest")
def ingest_documents():
    try:
        result = rag_service.ingest_documents()
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/search", response_model=SearchResponse)
def search_docs(request: ChatRequest):
    try:
        results = rag_service.search(request.question, top_k=3)
        return {
            "question": request.question,
            "results": results
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/ask")
def ask_with_rag(request: AskRequest):
    try:
        result = rag_service.answer_with_rag(
            question=request.question,
            history=[item.model_dump() for item in request.history],
            top_k=3
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))