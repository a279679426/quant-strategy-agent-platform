from __future__ import annotations

import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class KnowledgeBase:
    def __init__(self, corpus_file: Path):
        with corpus_file.open("r", encoding="utf-8") as fp:
            self.documents = json.load(fp)
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
        self.matrix = self.vectorizer.fit_transform([doc["content"] for doc in self.documents])

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        query_matrix = self.vectorizer.transform([query])
        scores = cosine_similarity(query_matrix, self.matrix).flatten()
        ranked: list[dict] = []
        for idx in scores.argsort()[::-1][:top_k]:
            doc = self.documents[idx]
            ranked.append(
                {
                    "id": doc["id"],
                    "title": doc["title"],
                    "category": doc["category"],
                    "score": float(scores[idx]),
                    "excerpt": doc["content"][:160],
                }
            )
        return ranked

    def search_many(self, queries: list[str], top_k: int = 5) -> list[dict]:
        merged: dict[str, dict] = {}
        for query in queries:
            normalized = query.strip()
            if not normalized:
                continue
            for item in self.search(normalized, top_k=top_k):
                existing = merged.get(item["id"])
                if existing is None or float(item["score"]) > float(existing["score"]):
                    merged[item["id"]] = item
        ranked = sorted(merged.values(), key=lambda item: item["score"], reverse=True)
        return ranked[:top_k]
