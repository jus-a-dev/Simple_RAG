# Simple RAG

A production-style retrieval-augmented generation (RAG) app in Django that runs entirely on free tiers.
You can chat with a pre-loaded corpus of **20,958 Wikipedia passages** or with your own documents. Every
answer shows how long each stage took and how good the retrieval was.

| | |
|---|---|
| Corpus | 20,958 passages (SQuAD v1.1), 22,663 chunks |
| Retrieval quality | **Recall@5 95.4%**, Recall@1 84.4%, MRR 0.890 on 500 held-out questions |
| Latency (p50) | 435 ms retrieval, **1.0 s end to end** with the LLM answer, on a laptop CPU |
| Cost | Nothing: local open-source models, open-source Qdrant, Groq's free API |

## Features

- **Two knowledge sources on one page**: the pre-loaded SQuAD corpus, or your own PDF, TXT, Markdown and DOCX
  uploads. Uploads are private to your browser session.
- **Hybrid retrieval**: dense embeddings and BM25 fused with RRF, then a cross-encoder reranker.
- **Cited answers** from Groq's free tier, with automatic fallback across models when a quota runs out.
- **Metrics on every answer**: latency per stage (embedding, search, rerank, generation) and retrieval
  quality (precision@k, recall@k, MRR, context precision, nDCG).
  - Questions from SQuAD are scored against ground truth.
  - Anything else is scored by an LLM judge in the background, so the answer is never delayed.
- **Dashboard** with live latency percentiles, live quality per k, offline evaluation runs and ingestion
  throughput.
- **Offline evaluation and benchmarks** as management commands. The results are exported to
  [`docs/results/`](docs/results/).

## Results

All numbers come from runs stored in [`docs/results/`](docs/results/). To regenerate that folder from your
own runs, use `python manage.py rag_export_results`.

**Setup**: 20,958 passages (22,663 chunks), 500 held-out SQuAD dev questions (the same seeded sample for every
run), k = 5, Qdrant server 1.20, and a laptop CPU (Ryzen 7 5800U, power-save governor).

### Retrieval pipeline

| Pipeline | R@1 | R@3 | R@5 | R@10 | MRR | Context precision | nDCG@5 | P@5 | Retrieval p50 / p95 |
|---|---|---|---|---|---|---|---|---|---|
| Baseline: bge-small, dense | 57.8% | 75.0% | 79.6% | 85.4% | 0.668 | 0.668 | 0.700 | 16.3% | 10 / 12 ms |
| arctic-embed-m, dense | 72.2% | 85.4% | 89.2% | 92.0% | 0.789 | 0.789 | 0.815 | 18.4% | 27 / 33 ms |
| + BM25 hybrid (RRF) | 77.0% | 90.0% | 93.2% | 95.6% | 0.839 | 0.839 | 0.863 | 19.2% | 27 / 32 ms |
| **+ rerank top 20 (default)** | **84.4%** | **93.2%** | **95.4%** | **96.8%** | **0.890** | **0.890** | **0.906** | **19.6%** | 371 / 423 ms |
| + rerank top 10 | 84.4% | 93.4% | 94.6% | 95.6% | 0.889 | 0.889 | 0.904 | 19.4% | 267 / 352 ms |

R@k is the share of questions whose gold passage is in the top k. Hit@5 equals R@5 here because every
question has one gold passage.

What each step contributes:

- **A better embedding model** is the largest single gain. arctic-embed-m adds 14.4 points of R@1 over
  bge-small.
- **BM25 hybrid** adds 4.0 points of R@5 at no extra latency. It catches the exact names and numbers that
  dense vectors miss.
- **The reranker** adds 7.4 points of R@1. On CPU it is also the most expensive retrieval stage.
- **Reranking 10 candidates instead of 20** (`RAG_CANDIDATES=10`) cuts retrieval latency by 28% and costs
  0.8 points of R@5.

### Latency per stage

These are the default pipeline's timings with answer generation (run #13), in milliseconds:

| Stage | p50 | p95 |
|---|---|---|
| Query embedding | 25 | 31 |
| Vector search (Qdrant server) | 9 | 22 |
| Rerank (20 candidates, CPU) | 399 | 465 |
| **Retrieval subtotal** | **435** | **503** |
| LLM generation (Groq `openai/gpt-oss-20b`) | 566 | 919 |
| **Total (what the user waits for)** | **1,014** | **1,469** |

The reranker and the LLM take about 95% of the time. Vector search on a Qdrant server takes under 10 ms. The
same search in embedded Qdrant took about 440 ms, which is why a server is recommended (see
[Quick start](#quick-start)).

### Answer quality

These answers are from the default pipeline with `openai/gpt-oss-20b`. Only the first 38 questions were
generated before the run reached the model's free daily request quota.

| Metric | Score |
|---|---|
| Exact match (official SQuAD normalisation) | 28.9% |
| Token F1 | 53.1% |
| Answer contains the gold answer | 78.9% |

Exact match is low because the model answers in short sentences rather than bare SQuAD spans. "Contains the
gold answer" is the fairer measure for a chat answer.

### Embedding models

This benchmark compares five open models with dense retrieval only. It uses the 2,067 SQuAD dev passages and
the same 500 questions (`python manage.py rag_benchmark_embeddings`):

| Model | R@1 | R@5 | R@10 | MRR | Query embed p50 |
|---|---|---|---|---|---|
| BAAI/bge-small-en-v1.5 | 65.8% | 88.8% | 92.6% | 0.752 | 21 ms |
| ibm-granite/granite-embedding-small-english-r2 | 67.2% | 87.8% | 92.6% | 0.758 | 22 ms |
| nomic-ai/nomic-embed-text-v1.5-Q | 65.4% | 88.4% | 93.6% | 0.745 | 39 ms |
| BAAI/bge-base-en-v1.5 | 67.8% | 90.2% | 94.8% | 0.769 | 62 ms |
| **snowflake/snowflake-arctic-embed-m** (default) | **77.6%** | **93.2%** | **95.6%** | **0.839** | 60 ms |

These scores are higher than in the pipeline table because this corpus is 10 times smaller.

### Ingestion

| Embedding model | Passages | Chunks | Total time | Chunks/s | Embedding share |
|---|---|---|---|---|---|
| snowflake-arctic-embed-m | 20,958 | 22,663 | 30.0 min | 12.6 | 92% |
| bge-small-en-v1.5 | 20,958 | 22,663 | 12.3 min | 30.7 | 81% |

Ingestion is CPU-bound by the embedding model. Chunking and BM25 encoding take seconds, and upserts take
about 2.3 minutes in embedded Qdrant. Copying finished vectors to a server with `rag_copy_store` takes about
10 seconds per collection.

## How the metrics are computed

### Ground truth (SQuAD)

Each SQuAD dev question is labelled with the one paragraph that answers it. The metrics are computed over
the top-k chunks:

- **Precision@k**: relevant chunks divided by k.
- **Recall@k**: gold paragraphs found divided by gold paragraphs.
- **MRR**: 1 divided by the rank of the first relevant chunk.
- **Context precision**: average precision@k, as RAGAS defines it.
- **nDCG@k**: computed with binary gain.

Labels are per paragraph but results are chunks. When a long gold paragraph is split and several of its
chunks are retrieved, recall, context precision and nDCG credit the paragraph once, at its first rank.
Precision@k counts every gold chunk, because each one is useful context.

With one gold paragraph per question, context precision equals MRR, and precision@5 is about 20% at best. So
read recall and MRR first.

Answers are scored with the official SQuAD normalisation, extended to Unicode punctuation. The answer
metrics are exact match, token F1 and "contains the gold answer".

### Live chat

A question that matches a SQuAD dev question is scored against ground truth. You can try one with the "Try a
labelled SQuAD question" button.

Every other question, including all questions about uploads, is scored by an LLM judge
(`qwen/qwen3.8-27b`). The judge labels the top 10 candidates in one Groq call:

- Precision@k comes from its labels.
- Recall@k is *pooled* recall: relevant chunks in the top k divided by relevant chunks among the 10 judged.
  This is the TREC pooling approximation, because true recall would need every chunk labelled.

The judge runs in the background. The answer is returned as soon as it is generated, and the scores appear
when the judge finishes.

### Latency

Latency is wall-clock time per stage, stored per query in `QueryLog`. The dashboard shows p50 and p95 over
the last 500 queries.

Models are warmed up in the background when the page first loads, so the first question does not pay the
ONNX cold start.

## Chunking

### Current strategy

Chunks are made by a recursive character splitter ([`rag/pipeline/chunking.py`](rag/pipeline/chunking.py),
`make_splitter`):

- It tries the separators `\n\n`, `\n`, `. ` and a space, in that order.
- Chunks are at most **1,200 characters** with **150 characters of overlap**. Change these with
  `RAG_CHUNK_SIZE` and `RAG_CHUNK_OVERLAP`.
- The document title is prepended to the text that gets embedded. This makes chunks like "He was born in
  1879…" retrievable.
- Point ids are deterministic (`uuid5` of source, document and chunk index), so re-running ingestion
  updates points instead of duplicating them.

### Why 1,200 characters

This is the length of SQuAD passages in characters:

| Mean | p50 | p90 | p99 | Max |
|---|---|---|---|---|
| 740 | 679 | 1,134 | 1,762 | 4,063 |

This is how many passages a chunk size would split:

| Chunk size | 300 | 500 | 800 | 1,000 | 1,200 | 1,500 |
|---|---|---|---|---|---|---|
| Passages longer than this | 19,848 (95%) | 18,075 (86%) | 6,953 (33%) | 3,421 (16%) | **1,649 (8%)** | 525 (3%) |

At 1,200 characters only 8% of passages are split, so the corpus is close to one chunk per passage. That
gives the LLM whole paragraphs and keeps answers intact. The cost is a longer prompt: k = 5 chunks are up to
about 6,000 characters.

### Planned experiment (help wanted)

Chunk size has not been benchmarked yet. The plan is a `rag_benchmark_chunking` command, built like
`rag_benchmark_embeddings`. It would rebuild a throwaway collection for each configuration from the 2,067
dev passages and evaluate the same 500 questions, both with dense retrieval and with hybrid + rerank.

| Configuration | Splitter | Size / overlap |
|---|---|---|
| Whole passage | none | – |
| Current | recursive | 1,200 / 150 |
| Medium | recursive | 800 / 100 |
| Small | recursive | 500 / 75 |
| Small, no overlap | recursive | 500 / 0 |
| Tiny | recursive | 300 / 50 |
| Sentence groups | 3 sentences | 1 sentence |

For each configuration, report:

- Retrieval quality: R@1, R@5, R@10, MRR and P@5.
- Chunk count and average chunk length.
- The context size sent to the LLM (k × average chunk length).
- Ingestion time.

Smaller chunks should raise precision and shrink the prompt, which saves Groq tokens. They may also split an
answer from the sentence that gives it meaning, and they produce more points to embed and search.

Relevance labels are per paragraph, and recall credits each paragraph once, so recall stays comparable
across chunk sizes. The legacy app already implements five strategies in
[`chat/services/chunking.py`](chat/services/chunking.py): recursive, character, token, sentence and
semantic. The sentence and semantic splitters there are a starting point for porting.

## Architecture

```
 SQuAD v1.1 ──► rag_download_squad ──► passages.jsonl + questions.jsonl (gold labels)
                                             │
 uploads (PDF/TXT/MD/DOCX) ──┐                    ▼
                        ├──► chunk (recursive, 1,200 chars, title header)
                        │      ├─► dense:  snowflake-arctic-embed-m  (local ONNX, 768-d)
                        │      └─► sparse: BM25 (Qdrant IDF)
                        └──────────► Qdrant collection (named dense + sparse vectors, payload filters)

 question ─► embed ─► hybrid search (dense + BM25, RRF fusion, top 20)
                     ─► cross-encoder rerank (ms-marco-MiniLM-L-6, local) ─► top k
                     ─► Groq LLM (openai/gpt-oss-20b) with numbered, cited context
                     ─► metrics: SQuAD ground truth, or LLM judge (in the background)
                     ─► QueryLog ─► Dashboard
```

| Component | Choice | Why |
|---|---|---|
| Dataset | SQuAD v1.1 train + dev paragraphs (20,958) | Every dev question comes with its gold paragraph and reference answers, so no hand-built evaluation set is needed. |
| Embeddings | `snowflake/snowflake-arctic-embed-m` (Apache-2.0), via fastembed/ONNX | Best of 5 open models on this data; runs on CPU without torch or an API. |
| Sparse | `Qdrant/bm25` | Catches exact names and numbers; fused with dense results using RRF. |
| Reranker | `Xenova/ms-marco-MiniLM-L-6-v2` (Apache-2.0) | Small cross-encoder that runs locally. |
| Vector DB | Qdrant | Hybrid search and payload filters (per-user uploads); embedded for development, a server or Qdrant Cloud for production. |
| LLM | Groq `openai/gpt-oss-20b` for answers, `qwen/qwen3.8-27b` for the relevance judge | Free tier. Separate models use separate per-minute token budgets. |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # only the legacy chat needs torch
pip install -r requirements.txt
cp .env.example .env    # then set GROQ_API_KEY (free at console.groq.com)
python manage.py migrate

python manage.py rag_download_squad          # about 40 MB; builds the corpus and the labelled questions
python manage.py rag_ingest_squad            # embeds and indexes all 20,958 passages
python manage.py rag_eval --modes dense,hybrid,hybrid_rerank --n 500
python manage.py rag_eval --modes hybrid_rerank --n 500 --generate 60   # adds answer EM/F1 via Groq

python manage.py runserver                   # http://127.0.0.1:8000 (dashboard: /#dashboard)
```

Ingestion is CPU-bound. It takes about 30 minutes on a laptop CPU and is several times faster on a desktop
CPU. Re-running ingestion is safe.

### Use a Qdrant server

Without `QDRANT_URL`, Qdrant runs embedded in the Django process. That is fine for trying things out, but
it has two limits:

- Search is much slower: about 440 ms instead of about 6 ms at 22K points.
- Only one process can open the store, so stop `runserver` while ingestion or evaluation runs.

To start a local server without Docker and move existing data over without re-embedding:

```bash
scripts/qdrant_local.sh &          # official static build, checksum-verified, listens on 127.0.0.1 only
echo "QDRANT_URL=http://127.0.0.1:6333" >> .env
python manage.py rag_copy_store --to-url http://127.0.0.1:6333
```

Other options are Docker Compose (below), `k8s/qdrant.yaml`, or a free Qdrant Cloud cluster with
`QDRANT_URL` and `QDRANT_API_KEY` set.

### Docker Compose

```bash
docker compose up -d --build
docker compose exec web python manage.py rag_download_squad
docker compose exec web python manage.py rag_ingest_squad
```

### Configuration

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | – | Free key from console.groq.com. Without it, retrieval and its metrics still work. |
| `GROQ_MODEL` | `openai/gpt-oss-20b` | Answer model. |
| `GROQ_FALLBACK_MODELS` | `openai/gpt-oss-120b,qwen/qwen3.8-27b,openai/gpt-oss-20b` | Tried in order when a model hits its rate limit. |
| `GROQ_TOKENS_PER_MINUTE` | 7000 | Pacing budget for `rag_eval --generate`. |
| `RAG_JUDGE_MODEL` | `qwen/qwen3.8-27b` | Relevance judge for unlabelled questions. |
| `RAG_EMBEDDING_MODEL` | `snowflake/snowflake-arctic-embed-m` | Any fastembed model; each model gets its own collection. |
| `RAG_RERANKER_MODEL` | `Xenova/ms-marco-MiniLM-L-6-v2` | Cross-encoder reranker. |
| `QDRANT_URL` / `QDRANT_API_KEY` | embedded at `DATA_DIR/qdrant` | Qdrant server or Qdrant Cloud. |
| `RAG_TOP_K` / `RAG_CANDIDATES` | 5 / 20 | Chunks sent to the LLM / candidates reranked. |
| `RAG_CHUNK_SIZE` / `RAG_CHUNK_OVERLAP` | 1200 / 150 | In characters. |
| `RAG_MAX_UPLOAD_MB` | 15 | Upload size limit. |
| `DATA_DIR` | project folder | Database, uploads, datasets, model cache. |

### Groq free tier

Limits are per model. In December 2026 they were about **100 requests per day** and 8,000 tokens per minute.
One RAG answer uses 1,000–1,500 tokens. The app handles these limits as follows:

- **Fallback chain**: when a model reaches its daily limit, requests move to the next model in
  `GROQ_FALLBACK_MODELS`, which roughly triples daily capacity. The chat shows which model answered.
- **Short per-minute limits**: a 429 with a short `retry-after` is waited out and retried on the same model.
- **The relevance judge** uses one request per unlabelled question. Untick "LLM judge" in the chat to save
  quota.
- **`rag_eval --generate N`** pins one model, so the metrics never mix models. It paces itself under
  `GROQ_TOKENS_PER_MINUTE` and stops cleanly at the daily limit.

## Project structure

```
rag/                            production RAG app (served at /)
  pipeline/
    config.py                   settings → RagSettings, per-model query/document prefixes
    datasets.py                 SQuAD download, corpus and question files, gold lookup
    chunking.py                 recursive splitter, deterministic point ids, title headers
    embedders.py                fastembed dense / BM25 / cross-encoder, warm-up
    store.py                    Qdrant collections, upsert, dense or hybrid (RRF) search, filters
    ingest.py                   batched ingestion with per-stage timings (SQuAD and uploads)
    retrieval.py                embed → search → rerank
    generation.py               Groq answers with citations, fallback and pacing
    judge.py                    LLM relevance judge (pooled precision/recall)
    metrics.py                  precision/recall/MRR/AP/nDCG, SQuAD EM/F1, percentiles
    service.py                  one question end to end, logged to QueryLog
    evaluation.py               offline evaluation runs (EvalRun)
  management/commands/          rag_download_squad, rag_ingest_squad, rag_eval,
                                rag_benchmark_embeddings, rag_copy_store, rag_export_results
  templates/rag/workspace.html  chat and dashboard (single page)
chat/                           original single-PDF chat, served at /legacy/
docs/results/                   exported evaluation results
scripts/qdrant_local.sh         local Qdrant server without Docker
k8s/                            Kubernetes manifests (app and Qdrant)
```

## Legacy PDF chat (`/legacy/`)

The original per-PDF chat still works at `/legacy/`. It builds one FAISS index per document and lets you
configure the LLM, embedding and chunking.

- **LLM**: Gemini, OpenAI, Anthropic or Groq. Saved API keys are encrypted at rest, which requires
  `RAG_CREDENTIAL_ENCRYPTION_KEY`. Generate one with
  `python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"`.
- **Embeddings**: local Sentence Transformers (CPU or CUDA), Gemini or OpenAI. The measured dimension is
  stored with each index, so mismatched vectors are rejected.
- **Chunking**: recursive, character, token, sentence or semantic, with a preview before indexing. Sentence
  and semantic splitting need the NLTK `punkt_tab` data, which the Docker image includes. For a local install:
  ```bash
  export NLTK_DATA="$HOME/.simple-rag-nltk"
  python -m nltk.downloader -d "$NLTK_DATA" punkt_tab
  ```
- **Anonymous settings** belong to the browser session and move to your account when you log in. To remove
  expired anonymous settings, schedule `python manage.py cleanup_rag_sessions`.

## Contributing

Contributions are welcome. Before opening a pull request:

1. Run the tests: `python manage.py test rag chat`.
2. Keep pull requests small and focused. Include tests for behaviour changes, and include benchmark numbers
   for retrieval changes.
3. Never commit `.env`, databases, datasets or model files. They are git-ignored.

Good places to start:

- The [chunking experiment](#planned-experiment-help-wanted) above.
- HTML uploads, or OCR for scanned PDFs.
- Running the tests and a linter in CI.
- Multilingual retrieval (for example Hindi) with a multilingual embedding model.

## License

The code is MIT-licensed (see [LICENSE](LICENSE)). The SQuAD v1.1 data is distributed under CC BY-SA 4.0.
