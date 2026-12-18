import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from rank_bm25 import BM25Okapi

def tokenize(text):
    return re.findall(r"[A-Za-z0-9]+", text.lower())

class HybridRetriever:
    """BM25 lexical retrieval + TF-IDF semantic-like retrieval, fused by RRF."""
    def __init__(self, documents):
        if not documents:
            raise ValueError("Cannot build a retriever without documents.")
        self.documents = documents
        self.tokens = [tokenize(d["text"]) for d in documents]
        self.bm25 = BM25Okapi(self.tokens)
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        self.matrix = self.vectorizer.fit_transform([d["text"] for d in documents])

    def search(self, query, top_k=5, rrf_k=60):
        q_tokens = tokenize(query)
        bm25_scores = self.bm25.get_scores(q_tokens)
        bm25_rank = np.argsort(bm25_scores)[::-1]
        q_vec = self.vectorizer.transform([query])
        dense_scores = cosine_similarity(q_vec, self.matrix).ravel()
        dense_rank = np.argsort(dense_scores)[::-1]

        fused = {}
        for rank, idx in enumerate(bm25_rank, 1):
            fused[int(idx)] = fused.get(int(idx), 0) + 1 / (rrf_k + rank)
        for rank, idx in enumerate(dense_rank, 1):
            fused[int(idx)] = fused.get(int(idx), 0) + 1 / (rrf_k + rank)

        selected = sorted(fused, key=fused.get, reverse=True)[:top_k]
        return [
            {**self.documents[i], "score": float(fused[i])}
            for i in selected
        ]
