# Hybrid RAG + Re-ranking

Documents se sawal-jawab ka system jo **do retrievers** (BM25 + Vector) ko
**Reciprocal Rank Fusion** se milata hai, phir **cross-encoder** se re-rank karta hai,
aur aakhir mein **Claude** se jawab leta hai.

```
             ┌─> BM25 (rank_bm25, keyword)  ──┐
question ────┤                                ├─> RRF fusion ─> Cross-encoder re-rank ─> top-4 ─> Claude ─> answer
             └─> Vector (MiniLM embeddings) ──┘        (top-20)        (ms-marco-MiniLM)
```

## Pehli (simple) approach se farq

| | Simple RAG | Yeh approach |
|---|---|---|
| Chunking | 500 chars, 100 overlap | **Same** |
| Retrieval | Sirf vector search | BM25 **+** vector search |
| Results jodna | — | Reciprocal Rank Fusion: `Σ 1/(60 + rank)` |
| Ranking | Cosine similarity | Cross-encoder re-ranker |
| Faida | Matlab samajhta hai | Matlab **aur** exact alfaaz (codes, naam, numbers) dono |

## Files

| File | Kaam |
|---|---|
| [config.py](config.py) | Saari settings (chunk size, models, top-k) |
| [rag/chunking.py](rag/chunking.py) | Step 1: documents load + chunking |
| [rag/retrievers.py](rag/retrievers.py) | Step 2: BM25 aur Vector retrievers |
| [rag/fusion.py](rag/fusion.py) | Step 3: Reciprocal Rank Fusion |
| [rag/reranker.py](rag/reranker.py) | Step 4: Cross-encoder re-ranker |
| [rag/llm.py](rag/llm.py) | Step 5: Claude se jawab |
| [rag/pipeline.py](rag/pipeline.py) | Sab steps ko jodta hai |
| [app.py](app.py) | Web frontend (Streamlit) |
| [main.py](main.py) | Command line (ask / chat / index) |
| [evaluate.py](evaluate.py) | Teen tareeqon ka comparison (Hit@k, MRR) |
| [data/](data/) | Documents (sample files diye gaye hain, apni .txt/.md/.pdf yahan daalein) |
| [eval_questions.json](eval_questions.json) | Evaluation ke sawal |

## Setup

```bash
pip install -r requirements.txt
```

LLM wale step ke liye project folder ki `.env` file kholein aur apni Groq key likhein:

```
GROQ_API_KEY=gsk_...
```

Claude use karna ho to `.env` mein `ANTHROPIC_API_KEY=...` likhein aur [config.py](config.py) mein `LLM_PROVIDER = "claude"` kar dein.

Key na ho to bhi system chalega. Us soorat mein jawab ki jagah retrieved chunks dikhaye jaayenge.
Pehli dafa chalane par embedding aur re-ranker models (~150 MB) download honge.

## Istemaal

### Web app (browser mein)

```bash
streamlit run app.py
```

Browser mein page khulega (http://localhost:8501). **Ask** tab mein sawal poochein. Wahan jawab, sources, aur har step (BM25 / Vector / RRF / Re-rank) ki ranking nazar aayegi. **Evaluation** tab mein teen tareeqon ka comparison hai. Sidebar se naye documents upload kar ke index dobara bana sakte hain.

### Terminal

```bash
python main.py ask "What does error E-5003 mean?"        # jawab + sources
python main.py ask "What does error E-5003 mean?" -v     # har step (BM25 / Vector / RRF / Re-rank) dikhao
python main.py ask "..." --no-llm                        # sirf retrieval
python main.py chat                                      # interactive mode
python main.py index                                     # data/ badalne ke baad index dobara banao
python evaluate.py                                       # comparison table + results.csv
```

## Evaluation

`evaluate.py` har sawal ko teen tareeqon se chalata hai:
1. **Vector only** (simple RAG baseline)
2. **Hybrid** (BM25 + Vector + RRF)
3. **Hybrid + Re-rank** (poori approach)

Aur do metrics nikalta hai:
- **Hit@4**: kitne sawalon mein sahi chunk top-4 mein aaya
- **MRR**: `1 / rank` (sahi chunk ka rank), sab sawalon ka average

Ek chunk "sahi" maana jaata hai agar us mein sawal ka `relevant_keyword` maujood ho.
