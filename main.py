"""Hybrid RAG + Re-ranking - command line.

Usage:
    python main.py index                    # build (or rebuild) the index from data/
    python main.py ask "your question"      # one question through the full pipeline
    python main.py ask "question" -v        # also show the results of every step
    python main.py chat                     # interactive mode
"""

import argparse
import sys

sys.stdout.reconfigure(encoding="utf-8")


def print_answer(answer, chunks):
    print("=" * 70)
    print("ANSWER:\n")
    print(answer if answer else "(LLM band hai — --no-llm)")
    print("\nSOURCES:")
    for i, c in enumerate(chunks, start=1):
        print(f"  [{i}] {c.source} (chunk {c.id})")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="Hybrid RAG (BM25 + Vector + RRF + Re-rank)")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("index", help="rebuild the index from the data/ folder")
    p_ask = sub.add_parser("ask", help="ask one question")
    p_ask.add_argument("question")
    p_ask.add_argument("-v", "--verbose", action="store_true", help="show every step")
    p_ask.add_argument("--no-llm", action="store_true", help="retrieval only, no LLM")
    p_chat = sub.add_parser("chat", help="interactive question answering")
    p_chat.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    from rag.pipeline import HybridRAG

    if args.cmd == "index":
        HybridRAG(use_llm=False, rebuild=True)
        print("Index ban gaya.")
        return

    if args.cmd == "ask":
        rag = HybridRAG(use_llm=not args.no_llm)
        answer, chunks = rag.ask(args.question, verbose=args.verbose)
        print_answer(answer, chunks)
        return

    rag = HybridRAG()
    print("Sawal likhein (exit ke liye 'q'):")
    while True:
        q = input("\n> ").strip()
        if q.lower() in {"q", "quit", "exit"}:
            break
        if q:
            print_answer(*rag.ask(q, verbose=args.verbose))


if __name__ == "__main__":
    main()
