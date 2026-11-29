"""The full Hybrid RAG pipeline in one class.

    query ─┬─> BM25 search  ───┐
           │                   ├─> RRF fusion ─> Cross-encoder re-rank ─> LLM ─> answer
           └─> Vector search ──┘
"""

import json

import numpy as np
from sentence_transformers import SentenceTransformer

import config
from rag.chunking import Chunk, chunk_documents, load_documents
from rag.fusion import reciprocal_rank_fusion
from rag.reranker import Reranker
from rag.retrievers import BM25Retriever, VectorRetriever

CHUNKS_FILE = config.INDEX_DIR / "chunks.json"
EMB_FILE = config.INDEX_DIR / "embeddings.npy"


class HybridRAG:
    def __init__(self, use_llm: bool = True, rebuild: bool = False):
        self.embedder = SentenceTransformer(config.EMBEDDING_MODEL)
        self.chunks = self.build_index() if rebuild else self._load_or_build_index()
        self.by_id = {c.id: c for c in self.chunks}

        self.bm25 = BM25Retriever(self.chunks)
        emb = np.load(EMB_FILE)
        self.vector = VectorRetriever(self.chunks, self.embedder, embeddings=emb)
        self.reranker = Reranker(config.RERANKER_MODEL)

        self.llm = None
        if use_llm:
            from rag.llm import make_llm
            self.llm = make_llm(config.LLM_PROVIDER, config.GROQ_MODEL, config.CLAUDE_MODEL)

    # ---------- Indexing ----------
    def _load_or_build_index(self):
        if CHUNKS_FILE.exists() and EMB_FILE.exists():
            data = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
            return [Chunk(**d) for d in data]
        return self.build_index()

    def build_index(self):
        docs = load_documents(config.DATA_DIR)
        if not docs:
            raise SystemExit(f"'{config.DATA_DIR}' mein koi .txt/.md/.pdf file nahi mili.")
        chunks = chunk_documents(docs, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
        print(f"{len(docs)} documents -> {len(chunks)} chunks. Embeddings ban rahi hain...")
        emb = VectorRetriever(chunks, self.embedder).embeddings

        config.INDEX_DIR.mkdir(exist_ok=True)
        CHUNKS_FILE.write_text(
            json.dumps([c.to_dict() for c in chunks], ensure_ascii=False, indent=1),
            encoding="utf-8",
        )
        np.save(EMB_FILE, emb)
        return chunks

    # ---------- Retrieval (three methods, for comparison) ----------
    def retrieve_vector_only(self, query, top_k=config.FINAL_TOP_K):
        """Baseline: the first (simple) RAG approach - vector search only."""
        return [self.by_id[i] for i, _ in self.vector.search(query, top_k)]

    def retrieve_hybrid(self, query, top_k=config.FINAL_TOP_K, return_debug=False):
        """BM25 + Vector, merged with RRF (no re-ranking)."""
        bm25_res = self.bm25.search(query, config.BM25_TOP_K)
        vec_res = self.vector.search(query, config.VECTOR_TOP_K)
        fused = reciprocal_rank_fusion([bm25_res, vec_res], k=config.RRF_K,
                                       top_k=config.FUSED_TOP_K)
        chunks = [self.by_id[i] for i, _ in fused]
        if return_debug:
            return chunks, {"bm25": bm25_res, "vector": vec_res, "fused": fused}
        return chunks[:top_k]

    def retrieve_hybrid_rerank(self, query, top_k=config.FINAL_TOP_K, return_debug=False):
        """Full approach: BM25 + Vector -> RRF -> cross-encoder re-rank."""
        candidates, debug = self.retrieve_hybrid(query, return_debug=True)
        reranked = self.reranker.rerank(query, candidates, top_k)
        if return_debug:
            debug["reranked"] = [(c.id, s) for c, s in reranked]
            return [c for c, _ in reranked], debug
        return [c for c, _ in reranked]

    # ---------- End-to-end ----------
    def ask(self, question: str, verbose: bool = False, return_debug: bool = False):
        chunks, debug = self.retrieve_hybrid_rerank(question, return_debug=True)
        if verbose:
            self._print_debug(debug)
        answer = self.llm.answer(question, chunks) if self.llm else None
        if return_debug:
            return answer, chunks, debug
        return answer, chunks

    def _print_debug(self, debug):
        def show(name, items, n=5):
            print(f"\n--- {name} (top {n}) ---")
            for rank, (cid, score) in enumerate(items[:n], start=1):
                c = self.by_id[cid]
                print(f"{rank}. [chunk {cid} | {c.source} | score {score:.4f}] {c.text[:90]}...")

        show("BM25", debug["bm25"])
        show("Vector", debug["vector"])
        show("RRF Fused", debug["fused"])
        show("Cross-encoder Re-ranked", debug["reranked"], n=config.FINAL_TOP_K)
        print()
