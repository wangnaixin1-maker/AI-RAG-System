import os
import json
import numpy as np
from typing import List, Dict, Tuple
from app.core.config import VECTOR_DB_DIR

VECTOR_PATH = os.path.join(VECTOR_DB_DIR, "vectors.npy")
META_PATH = os.path.join(VECTOR_DB_DIR, "metadata.json")


class VectorStore:
    def __init__(self):
        self.vectors = None
        self.metadata = []

    def build_index(self, vectors: np.ndarray, metadata: List[Dict]):
        if vectors is None or len(vectors) == 0:
            raise ValueError("向量为空，无法构建索引。")

        self.vectors = np.asarray(vectors, dtype="float32")
        self.metadata = metadata

    def save(self):
        if self.vectors is None:
            raise ValueError("索引为空，无法保存。")

        np.save(VECTOR_PATH, self.vectors)

        with open(META_PATH, "w", encoding="utf-8") as f:
            json.dump(self.metadata, f, ensure_ascii=False, indent=2)

    def load(self):
        if not os.path.exists(VECTOR_PATH) or not os.path.exists(META_PATH):
            raise FileNotFoundError("向量索引文件不存在，请先构建知识库。")

        self.vectors = np.load(VECTOR_PATH)

        with open(META_PATH, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

    def search(self, query_vector: np.ndarray, top_k: int = 3) -> List[Tuple[float, Dict]]:
        if self.vectors is None:
            self.load()

        query_vector = np.asarray(query_vector, dtype="float32").reshape(-1)

        # TF-IDF 默认已经做过 L2 归一化，这里点积可近似当余弦相似度
        scores = self.vectors @ query_vector
        top_indices = np.argsort(-scores)[:top_k]

        results = []
        for idx in top_indices:
            if idx < 0 or idx >= len(self.metadata):
                continue
            results.append((float(scores[idx]), self.metadata[idx]))

        return results