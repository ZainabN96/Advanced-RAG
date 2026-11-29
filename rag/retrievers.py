"""Step 2: Two retrievers - BM25 (keyword) and Vector (semantic).

Both share the same interface: search(query, top_k) -> [(chunk_id, score)],
best result first.
"""

import re

import numpy as np
from rank_bm25 import BM25Okapi

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "to", "of", "and", "or",
    "in", "on", "at", "for", "with", "by", "it", "this", "that", "as", "from",
    "what", "which", "who", "how", "why", "when", "does", "do", "did", "can",
}


def tokenize(text: str) -> list[str]:
    """Lowercase, keep only words/numbers, drop stopwords."""
    tokens = re.findall(r"\w+", text.lower())
    return [t for t in tokens if t not in STOPWORDS]


class BM25Retriever:
    """Keyword search: chunks containing more (and rarer) query words rank higher."""

    def __init__(self, chunks):
        self.chunk_ids = [c.id for c in chunks]
        self.bm25 = BM25Okapi([tokenize(c.text) for c in chunks])

    def search(self, query: str, top_k: int):
        scores = self.bm25.get_scores(tokenize(query))
        order = np.argsort(scores)[::-1][:top_k]
        return [(self.chunk_ids[i], float(scores[i])) for i in order if scores[i] > 0]


class VectorRetriever:
    """Semantic search: cosine similarity between query and chunk embeddings."""

    def __init__(self, chunks, model, embeddings: np.ndarray | None = None):
        self.chunk_ids = [c.id for c in chunks]
        self.model = model
        if embeddings is None:
            embeddings = self.embed([c.text for c in chunks])
        self.embeddings = embeddings

    def embed(self, texts):
        # normalized vectors -> dot product equals cosine similarity
        return self.model.encode(
            texts, normalize_embeddings=True, show_progress_bar=len(texts) > 50
        ).astype(np.float32)

    def search(self, query: str, top_k: int):
        q = self.embed([query])[0]
        scores = self.embeddings @ q
        order = np.argsort(scores)[::-1][:top_k]
        return [(self.chunk_ids[i], float(scores[i])) for i in order]
