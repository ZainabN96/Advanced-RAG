"""Step 3: Reciprocal Rank Fusion (RRF).

BM25 scores (e.g. 0..30) and cosine scores (-1..1) are on different scales, so
they cannot be added directly. RRF only looks at RANK:

    RRF_score(chunk) = sum over lists of  1 / (k + rank_in_that_list)

A chunk ranked high in both lists gets the highest fused score.
"""


def reciprocal_rank_fusion(result_lists, k: int = 60, top_k: int | None = None):
    """result_lists: [[(chunk_id, score), ...], ...]  ->  [(chunk_id, rrf_score), ...]"""
    fused: dict[int, float] = {}
    for results in result_lists:
        for rank, (chunk_id, _score) in enumerate(results, start=1):
            fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (k + rank)
    ranked = sorted(fused.items(), key=lambda x: x[1], reverse=True)
    return ranked[:top_k] if top_k else ranked
