import os
import numpy as np
import requests
from typing import List, Dict, Optional

from app.core.config import DOCS_DIR, OLLAMA_BASE_URL, OLLAMA_MODEL_NAME
from app.services.document_service import read_document, split_text
from app.services.embedding_service import EmbeddingService
from app.services.vector_store import VectorStore


class RAGService:
    def __init__(self):
        self.embedding_service = EmbeddingService()
        self.vector_store = VectorStore()

    def ingest_documents(self) -> Dict:
        valid_exts = {".txt", ".pdf"}
        files = [
            f for f in os.listdir(DOCS_DIR)
            if os.path.splitext(f)[1].lower() in valid_exts
        ]

        if not files:
            raise ValueError("docs 目录下没有可用文档，请先上传 txt 或 pdf。")

        all_chunks = []
        metadata = []

        for file_name in files:
            file_path = os.path.join(DOCS_DIR, file_name)
            text = read_document(file_path)
            chunks = split_text(text)

            for i, chunk in enumerate(chunks):
                all_chunks.append(chunk)
                metadata.append({
                    "file_name": file_name,
                    "chunk_id": i,
                    "text": chunk
                })

        if not all_chunks:
            raise ValueError("未能从文档中提取有效文本。")

        vectors = self.embedding_service.encode_texts(all_chunks)
        vectors = np.array(vectors, dtype="float32")

        self.vector_store.build_index(vectors, metadata)
        self.vector_store.save()

        return {
            "file_count": len(files),
            "chunk_count": len(all_chunks),
            "message": "知识库构建完成"
        }

    def search(self, question: str, top_k: int = 3) -> List[Dict]:
        query_vector = self.embedding_service.encode_query(question)
        results = self.vector_store.search(query_vector, top_k=top_k)

        formatted = []
        for score, item in results:
            formatted.append({
                "score": float(score),
                "file_name": item["file_name"],
                "chunk_id": item["chunk_id"],
                "text": item["text"]
            })

        return formatted

    def call_ollama(self, prompt: str) -> str:
        url = f"{OLLAMA_BASE_URL}/api/generate"

        payload = {
            "model": OLLAMA_MODEL_NAME,
            "prompt": prompt,
            "stream": False
        }

        try:
            response = requests.post(url, json=payload, timeout=120)
            response.raise_for_status()
            data = response.json()
            return data.get("response", "").strip()
        except Exception as e:
            return f"Ollama 调用失败：{str(e)}"

    def build_history_text(self, history: Optional[List[Dict]]) -> str:
        if not history:
            return "无"

        recent_history = history[-6:]
        lines = []
        for item in recent_history:
            role = item.get("role", "user")
            content = item.get("content", "").strip()
            if not content:
                continue

            if role == "assistant":
                lines.append(f"助手：{content}")
            else:
                lines.append(f"用户：{content}")

        return "\n".join(lines) if lines else "无"

    def answer_with_rag(
        self,
        question: str,
        history: Optional[List[Dict]] = None,
        top_k: int = 3
    ) -> Dict:
        results = self.search(question, top_k)

        if not results:
            return {
                "question": question,
                "answer": "没有找到相关知识。",
                "references": []
            }

        context = "\n\n".join([
            f"[来源: {r['file_name']} | 分块: {r['chunk_id']}]\n{r['text']}"
            for r in results
        ])

        history_text = self.build_history_text(history)

        prompt = f"""
你是一个知识库问答助手，请严格根据参考资料回答问题。
如果参考资料不足以回答，就说：根据当前知识库无法确定。
回答尽量简洁、清楚，不要编造。
如果有历史对话，请结合历史问题理解当前用户意图，但回答仍必须以参考资料为准。

【历史对话】
{history_text}

【当前用户问题】
{question}

【参考资料】
{context}
"""

        answer = self.call_ollama(prompt)

        return {
            "question": question,
            "answer": answer,
            "references": results
        }