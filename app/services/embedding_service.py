import os
import pickle
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from app.core.config import VECTOR_DB_DIR

VECTORIZER_PATH = os.path.join(VECTOR_DB_DIR, "tfidf_vectorizer.pkl")


class EmbeddingService:
    def __init__(self):
        self.vectorizer = None

    def _build_vectorizer(self):
        # 用字符 ngram，兼容中文，不依赖分词器
        return TfidfVectorizer(
            analyzer="char",
            ngram_range=(2, 4),
            min_df=1,
            norm="l2"
        )

    def save_vectorizer(self):
        if self.vectorizer is None:
            raise ValueError("vectorizer 为空，无法保存。")

        with open(VECTORIZER_PATH, "wb") as f:
            pickle.dump(self.vectorizer, f)

    def load_vectorizer(self):
        if not os.path.exists(VECTORIZER_PATH):
            raise FileNotFoundError("向量器文件不存在，请先执行 ingest 构建知识库。")

        with open(VECTORIZER_PATH, "rb") as f:
            self.vectorizer = pickle.load(f)

    def encode_texts(self, texts):
        if not texts:
            return np.empty((0, 0), dtype="float32")

        self.vectorizer = self._build_vectorizer()
        vectors = self.vectorizer.fit_transform(texts).toarray().astype("float32")
        self.save_vectorizer()
        return vectors

    def encode_query(self, query: str):
        if self.vectorizer is None:
            self.load_vectorizer()

        vector = self.vectorizer.transform([query]).toarray().astype("float32")
        return vector[0]