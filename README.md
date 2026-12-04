# Self-Healing RAG

A chatbot that answers questions from company documents and checks its own answers. If the documents do not support an answer, it searches again. If it still finds no proof, it says so instead of guessing.

The documents belong to a made-up company, HelioVolt: 30 files in PDF (including scanned pages), DOCX, CSV, JSON, Markdown and plain text.

## How it works

1. **Plan.** A follow-up question is rewritten so it makes sense on its own. The question is marked as a simple lookup, a calculation over a table, or a multi-step question, and extra search queries are written.
2. **Retrieve.** Vector search (ChromaDB) and keyword search (BM25) are combined, then a cross-encoder re-ranks the results.
3. **Grade.** Each passage is checked: does it state a fact needed for the answer?
4. **Rewrite.** If facts are still missing, new search queries are written and the search runs again, up to 3 rounds.
5. **Generate.** The answer is written only from the useful passages, with citations.
6. **Verify.** The answer is checked against the passages. A risky answer goes back for another search.

The yes/no decisions (steps 3 and 6, and parts of step 1) are made by Jev, TypeSafe's decision model, which returns a probability for each question. LLMs on Groq write the search queries and the answers.

## Built with

| Part | Tool |
|---|---|
| Workflow and chat memory | LangGraph with SQLite |
| Search | ChromaDB, BM25, cross-encoder `ms-marco-MiniLM-L6-v2` |
| Embeddings | `Qwen/Qwen3-Embedding-0.6B` (Hugging Face, runs on CPU) |
| Document parsing | pymupdf4llm, python-docx, RapidOCR |
| Yes/no decisions | Jev (TypeSafe) |
| Answers and query rewriting | `gpt-oss-120b` and `gpt-oss-20b` on Groq |
| Interface | Streamlit |

## Evaluation

The test set (`eval/golden.jsonl`) has 320 hand-written questions:

| Question type | Count |
|---|---|
| Fact | 192 |
| Table | 31 |
| Multi-step | 25 |
| Not answerable from the documents | 20 |
| Calculation over many rows | 17 |
| Scanned page (OCR) | 13 |
| Reworded | 12 |
| Numeric | 6 |
| Chart | 4 |

**Result on the 320 questions: 97.2% accuracy and 100% source recall.**

### Saved runs: plain RAG and the full pipeline

`eval/results/` holds one saved run of each. The table compares them on the 68 questions that both runs cover.

| | Plain RAG | Full pipeline |
|---|---|---|
| Correct answers | 67 / 68 | 67 / 68 |
| Right source found | 68 / 68 | 67 / 68 |
| Passages given to the answer model (average) | 10 | 2.9 |
| Input tokens of the answer model (average) | 2,044 | 972 |

On these questions both are equally accurate. The full pipeline gives the answer model far less text, and spends extra Jev calls on checking it.

## Run it

Needs Python 3.13, [uv](https://docs.astral.sh/uv/), a Groq API key and a TypeSafe API key.

Create a `.env` file:

```
GROQ_API_KEY=
TYPESAFE_API_KEY=
```

Then:

```bash
uv sync
uv run python ingest.py
uv run streamlit run app.py
```

`ingest.py` reads the documents and builds the search index. The first run downloads the embedding and re-ranking models.

To run the evaluation:

```bash
uv run python evaluate.py              # full pipeline
uv run python evaluate.py --baseline   # plain RAG
```

A run continues from the saved results. Add `--fresh` to start over.

## Files

| File | What it does |
|---|---|
| `parse.py` | Turns every document format into Markdown |
| `ingest.py` | Splits documents into chunks and builds the index |
| `search.py` | Hybrid search and re-ranking |
| `checks.py` | The Jev questions and their thresholds |
| `graph.py` | The LangGraph workflow |
| `evaluate.py` | Runs the test set and grades the answers |
| `app.py` | Chat interface |
