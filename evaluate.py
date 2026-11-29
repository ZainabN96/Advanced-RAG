"""Compare three methods (retrieval quality only, no LLM):

  1. Vector only            (the first / simple RAG approach)
  2. Hybrid (BM25+Vector+RRF)
  3. Hybrid + Re-rank       (this approach)

Metrics:
  Hit@k : fraction of questions whose relevant chunk appears in the top k
  MRR   : mean of 1 / (rank of the first relevant chunk)

A chunk counts as "relevant" if it contains the question's `relevant_keyword`.

Usage:  python evaluate.py          (also saves results.csv)
"""

import csv
import json
import sys

import config

K = config.FINAL_TOP_K
METHOD_NAMES = ["Vector only (baseline)", "Hybrid (BM25+Vector+RRF)", "Hybrid + Re-rank"]


def first_relevant_rank(chunks, keyword):
    for rank, c in enumerate(chunks, start=1):
        if keyword.lower() in c.text.lower():
            return rank
    return None


def load_questions():
    return json.loads((config.BASE_DIR / "eval_questions.json").read_text(encoding="utf-8"))


def run_evaluation(rag, questions):
    """Returns (rows, summary).

    rows:    one dict per question with the rank of the first relevant chunk per method
             (None = not found in the top k)
    summary: {method: {"hit": Hit@k, "mrr": MRR}}
    """
    methods = dict(zip(METHOD_NAMES, [
        rag.retrieve_vector_only,
        rag.retrieve_hybrid,
        rag.retrieve_hybrid_rerank,
    ]))
    rows = []
    totals = {m: {"hits": 0, "rr": 0.0} for m in methods}
    for q in questions:
        row = {"question": q["question"]}
        for name, fn in methods.items():
            rank = first_relevant_rank(fn(q["question"], top_k=K), q["relevant_keyword"])
            row[name] = rank
            if rank:
                totals[name]["hits"] += 1
                totals[name]["rr"] += 1.0 / rank
        rows.append(row)

    n = len(questions)
    summary = {m: {"hit": t["hits"] / n, "mrr": t["rr"] / n} for m, t in totals.items()}
    return rows, summary


def main():
    from rag.pipeline import HybridRAG

    sys.stdout.reconfigure(encoding="utf-8")
    rag = HybridRAG(use_llm=False)
    rows, summary = run_evaluation(rag, load_questions())

    def fmt(rank):
        return str(rank) if rank else "-"

    print(f"\nRank of first relevant chunk (top {K}):\n")
    print(f"{'Question':60} | {'Vec':>4} | {'Hyb':>4} | {'H+RR':>4}")
    print("-" * 82)
    for r in rows:
        vals = [fmt(r[m]) for m in METHOD_NAMES]
        print(f"{r['question'][:60]:60} | {vals[0]:>4} | {vals[1]:>4} | {vals[2]:>4}")

    print(f"\n{'Method':28} | Hit@{K}  |  MRR")
    print("-" * 46)
    for name, s in summary.items():
        print(f"{name:28} | {s['hit']:6.2f} | {s['mrr']:5.3f}")

    out = config.BASE_DIR / "results.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["question", *METHOD_NAMES])
        writer.writeheader()
        writer.writerows({k: (fmt(v) if k != "question" else v) for k, v in r.items()} for r in rows)
        writer.writerow({"question": f"Hit@{K}", **{m: f"{s['hit']:.2f}" for m, s in summary.items()}})
        writer.writerow({"question": "MRR", **{m: f"{s['mrr']:.3f}" for m, s in summary.items()}})
    print(f"\nResults saved: {out.name}")


if __name__ == "__main__":
    main()
