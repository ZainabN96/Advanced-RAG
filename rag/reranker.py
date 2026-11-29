"""Step 4: Cross-encoder re-ranking.

A bi-encoder (vector search) embeds the query and the chunk SEPARATELY - fast
but less accurate. A cross-encoder reads query + chunk TOGETHER and outputs a
direct relevance score - more accurate but slow. That is why it only runs on
the top ~20 candidates from fusion.
"""

from sentence_transformers import CrossEncoder


class Reranker:
    def __init__(self, model_name: str):
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, candidates, top_k: int):
        """candidates: [Chunk, ...] -> [(Chunk, score), ...] best first."""
        if not candidates:
            return []
        pairs = [(query, c.text) for c in candidates]
        scores = self.model.predict(pairs)
        ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
        return [(c, float(s)) for c, s in ranked[:top_k]]
