# Production-Grade RAG System

A retrieval-augmented question answering system over public Indian insurance policy wordings and IRDAI regulations, built in three phases: a working RAG, production-quality retrieval and citations, and measured faithfulness with a CI quality gate.

## Status

Phase 1, Week 1: PDF ingestion and top-k vector retrieval.

## Layout

```
config/            settings.py holds every constant; prompts/ holds versioned prompts
src/ingest/        pdf_parser, tokenizer, chunker, embedder, gemini_embedder, retry_policy, pipeline
src/storage/       VectorStore interface and the Chroma implementation
src/retrieve/      VectorRetriever with latency, token and chunk logging
src/generate/      Week 2
src/evaluate/      Phase 3
src/observability/ structured retrieval logs (logs/retrieval_events.jsonl)
data/raw/          PDFs (not committed; list sources in SOURCES.md)
data/golden/       golden question set
tests/             unit tests, runnable offline
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pytest -q
export GEMINI_API_KEY=your-key-here
```

Tests mock the Gemini API, so they run offline without a key.

## Usage

```bash
python -m src.cli ingest
python -m src.cli query --question "What is the waiting period for cataract surgery?" --top-k 5
python -m src.cli query --questions-file data/golden/week1_questions.txt
```

The first run downloads the tiktoken encoding. Embeddings come from the Gemini API (`gemini-embedding-2`, 768 dimensions), so ingesting and querying need `GEMINI_API_KEY`.

## How ingestion works

1. Each PDF is parsed page by page, keeping the file name and page number.
2. Pages of a document are joined and split into 700-token windows with 100 tokens of overlap. Each chunk records the first and last page it spans.
3. Chunks are embedded in batches through Gemini, with exponential backoff and jitter on rate limits (429) and server errors, and upserted into Chroma with their metadata. Re-ingesting a file replaces its old chunks.
4. Every retrieval appends a JSON line with the question, retrieved chunks, scores, latency and token counts.

## Design decisions

| Decision | Choice | Why |
|----------|--------|-----|
| Embedding model | Gemini embedding API | Chosen for embedding quality via an API; rate limits and latency are an accepted trade-off, handled with retries and backoff. Documents and queries get different task prefixes. |
