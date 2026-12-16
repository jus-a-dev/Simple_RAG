# Simple RAG → Production RAG

A Django RAG application with two ways to chat, on one page:

1. **A pre-loaded corpus of 20,958 Wikipedia passages** (SQuAD v1.1, open data, CC BY-SA 4.0), whose
   10,570 human-labelled questions double as a golden dataset: no hand-built eval set needed.
2. **Your own documents** (PDF, TXT, Markdown), uploaded and indexed in seconds.

Every answer shows its **latency per stage** (query embedding, vector search, rerank, LLM generation)
and its **retrieval quality** (precision@k, recall@k, MRR, context precision, nDCG). A **Dashboard**
tab aggregates live queries, offline evaluation runs and ingestion throughput.

Everything runs on free tiers: open-source models run locally on CPU, Qdrant is open source (or the
Qdrant Cloud free tier), and answers come from Groq's free API.

## Architecture

```
 SQuAD v1.1 ──► rag_download_squad ──► passages.jsonl + questions.jsonl (gold labels)
                                             │
 uploads (PDF/TXT/MD) ──┐                    ▼
                        ├──► chunk (recursive, 1200 chars, title header)
                        │      ├─► dense:  snowflake-arctic-embed-m  (local ONNX, 768-d)
                        │      └─► sparse: BM25 (Qdrant IDF)
                        └──────────► Qdrant collection (named dense + sparse vectors, payload filters)

 question ─► embed ─► hybrid search (dense + BM25, RRF fusion, top 20)
                     ─► cross-encoder rerank (ms-marco-MiniLM-L-6, local) ─► top k
                     ─► Groq LLM (openai/gpt-oss-20b) with numbered, cited context
                     ─► metrics: SQuAD ground truth, or LLM judge (qwen3, in the background)
                     ─► QueryLog ─► Dashboard
```

| Component | Choice | Why |
|---|---|---|
| Dataset | SQuAD v1.1 train + dev paragraphs (20,958) | Every dev question comes with its gold paragraph and reference answers, so recall/precision and EM/F1 need no labelling. |
| Embeddings | `snowflake/snowflake-arctic-embed-m` (Apache-2.0), via fastembed/ONNX | Best of 5 open models on this data (table below); no torch, no API. |
| Sparse | `Qdrant/bm25` | Catches exact names/numbers dense vectors miss; fused with RRF. |
| Reranker | `Xenova/ms-marco-MiniLM-L-6-v2` (Apache-2.0) | Small cross-encoder; tens of ms for 20 candidates once warm. |
| Vector DB | Qdrant | Hybrid search, payload filters (per-user uploads), embedded mode for dev and a server/cloud for prod. |
| LLM | Groq `openai/gpt-oss-20b` (answers), `qwen/qwen3.8-27b` (relevance judge) | Free tier; separate models draw on separate per-minute token budgets. |

### Embedding model selection

Dense-only retrieval on the 2,067 SQuAD dev passages, 500 dev questions, same pipeline for each model
(`python manage.py rag_benchmark_embeddings`):

| Model | Recall@1 | Recall@5 | Recall@10 | MRR | Query embed p50 |
|---|---|---|---|---|---|
| BAAI/bge-small-en-v1.5 (previous default) | 65.8% | 88.8% | 92.6% | 0.752 | 21 ms |
| ibm-granite/granite-embedding-small-english-r2 | 67.2% | 87.8% | 92.6% | 0.758 | 22 ms |
| nomic-ai/nomic-embed-text-v1.5-Q | 65.4% | 88.4% | 93.6% | 0.745 | 39 ms |
| BAAI/bge-base-en-v1.5 | 67.8% | 90.2% | 94.8% | 0.769 | 62 ms |
| **snowflake/snowflake-arctic-embed-m** | **77.6%** | **93.2%** | **95.6%** | **0.839** | 60 ms |

### Results on the full corpus

20,958 passages (22,663 chunks), the same 500 held-out SQuAD dev questions for every run, k = 5,
Qdrant server 1.20 on a laptop CPU (Ryzen 7 5800U, power-save governor). Reproduce with `rag_eval`.

| Pipeline | Recall@1 | Recall@5 | Recall@10 | MRR | Context precision | nDCG@5 | Retrieval p50 / p95 |
|---|---|---|---|---|---|---|---|
| Before: bge-small, dense | 57.8% | 79.6% | 85.4% | 0.668 | 0.668 | 0.700 | 10 / 12 ms |
| arctic-embed-m, dense | 72.2% | 89.2% | 92.0% | 0.789 | 0.789 | 0.815 | 27 / 33 ms |
| + BM25 hybrid (RRF) | 77.0% | 93.2% | 95.6% | 0.839 | 0.839 | 0.863 | 27 / 32 ms |
| **+ rerank top 20 (default)** | **84.4%** | **95.4%** | **96.8%** | **0.890** | **0.890** | **0.906** | 371 / 423 ms |
| + rerank top 10 | 84.4% | 94.6% | 95.6% | 0.889 | 0.889 | 0.904 | 267 / 352 ms |

Precision@5 is 16.3% for the baseline and 19.6% for the default pipeline, where 20% means one
relevant chunk in five (each question has one gold passage). The cross-encoder costs about 330 ms on this CPU; `RAG_CANDIDATES=10` saves 40% of
it for 0.8 points of recall@5.

**Answers** (Groq `openai/gpt-oss-20b`, default pipeline, first 38 questions; the run stopped at the
model's free daily request quota): exact match 28.9%, token F1 53.1%, contains the gold answer 78.9%;
generation p50 566 ms with requests paced under the per-minute token limit. EM is low because the model
answers in short sentences rather than bare SQuAD spans.

**Ingestion**: 22,663 chunks in 30 min with arctic-embed-m (12.6 chunks/s; 92% of the time is CPU embedding)
versus 12 min with bge-small. BM25 encoding and chunking take seconds, and upserts take about 2 minutes in
embedded Qdrant. Copying finished vectors to a server takes about 10 s per collection (`rag_copy_store`).

## How the metrics are computed

* **Ground truth (SQuAD).** A SQuAD dev question is relevant to exactly one paragraph. For the top-k
  chunks: precision@k = relevant chunks / k, recall@k = gold paragraphs found / gold paragraphs,
  MRR = 1 / rank of the first relevant chunk, context precision = average precision@k (the RAGAS
  definition), nDCG@k with binary gain. Results are chunks but labels are paragraphs: when a long gold
  paragraph is split and several of its chunks are retrieved, recall, context precision and nDCG credit it
  once, at its first rank, while precision@k counts every gold chunk. With one gold paragraph, context
  precision therefore equals MRR, and precision@k is about 1/k at best (20% at k = 5), so read recall@k
  and MRR first. Answers are scored with the official SQuAD
  normalisation: exact match, token F1, and "contains gold answer" (fairer to a full-sentence answer).
* **Live chat.** If the question matches a SQuAD dev question (try **Try a labelled SQuAD question**), it
  is scored against ground truth. Anything else, including every question about uploads, is scored by
  an LLM judge that labels the top 10 candidates in one Groq call: precision@k from its labels, and
  *pooled* recall@k = relevant in top k / relevant among the 10 judged (TREC-style pooling; true recall
  would need every chunk labelled). The judge runs in the background: the answer is returned as soon as it
  is generated ("total" latency) and the scores appear when the judge finishes.
* **Latency.** Wall-clock per stage, stored per query in `QueryLog`; the dashboard shows p50/p95 over the
  last 500 queries. Models are warmed up in the background when the page first loads, so the first
  question does not pay the ONNX cold start.

## Quick start (local)

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # only the legacy chat needs torch
pip install -r requirements.txt
cp .env.example .env    # then set GROQ_API_KEY (free at console.groq.com)
python manage.py migrate

python manage.py rag_download_squad          # ~40 MB, builds the corpus and labelled questions
python manage.py rag_ingest_squad            # embeds + indexes all 20,958 passages
python manage.py rag_eval --modes dense,hybrid,hybrid_rerank --n 500
python manage.py rag_eval --modes hybrid_rerank --n 500 --generate 60   # adds answer EM/F1 via Groq

DEBUG=True python manage.py runserver        # http://127.0.0.1:8000  (dashboard: /#dashboard)
```

Ingestion speed is CPU-bound. On a laptop Ryzen 7 5800U in power-save mode it takes about 30 minutes
for arctic-embed-m (12.6 chunks/s) and about 12 minutes for bge-small; a desktop CPU is several
times faster. Re-running ingestion is safe: point ids are deterministic, so it upserts rather than duplicates.

**Use a Qdrant server for real latency.** Without `QDRANT_URL`, Qdrant runs embedded in the Django
process: fine for trying things out, but it searches in Python (hybrid search took about 440 ms at 22K
points versus about 6 ms on the server) and only one process can open it, so you must stop
`runserver` while ingestion or evaluation runs. Start a local server without Docker, then move existing data
over without re-embedding:

```bash
scripts/qdrant_local.sh &                                  # official static build, checksum-verified, 127.0.0.1 only
echo "QDRANT_URL=http://127.0.0.1:6333" >> .env
python manage.py rag_copy_store --to-url http://127.0.0.1:6333
```

Alternatively run `docker compose up`, apply `k8s/qdrant.yaml`, or create a free Qdrant Cloud cluster and set
`QDRANT_URL` and `QDRANT_API_KEY`.

### Docker Compose

```bash
docker compose up -d --build
docker compose exec web python manage.py rag_download_squad
docker compose exec web python manage.py rag_ingest_squad
```

### Configuration

| Variable | Default | |
|---|---|---|
| `GROQ_API_KEY` | – | Free key from console.groq.com. Without it, retrieval and its metrics still work. |
| `GROQ_MODEL` | `openai/gpt-oss-20b` | Answer model. |
| `RAG_JUDGE_MODEL` | `qwen/qwen3.8-27b` | Relevance judge for unlabelled questions. |
| `RAG_EMBEDDING_MODEL` | `snowflake/snowflake-arctic-embed-m` | Any fastembed model; each model gets its own collection. |
| `RAG_RERANKER_MODEL` | `Xenova/ms-marco-MiniLM-L-6-v2` | |
| `QDRANT_URL` / `QDRANT_API_KEY` | embedded at `DATA_DIR/qdrant` | Qdrant server or Qdrant Cloud. |
| `RAG_TOP_K` / `RAG_CANDIDATES` | 5 / 20 | Chunks sent to the LLM / candidates reranked. |
| `RAG_CHUNK_SIZE` / `RAG_CHUNK_OVERLAP` | 1200 / 150 | Characters. |
| `GROQ_FALLBACK_MODELS` | `openai/gpt-oss-120b,qwen/qwen3.8-27b,openai/gpt-oss-20b` | Tried in order on rate limits. |
| `GROQ_TOKENS_PER_MINUTE` | 7000 | Pacing budget for `rag_eval --generate`. |

### Groq free tier

Limits are per model. In December 2026 the free tier allowed about **100 requests per day** and 8,000 tokens
per minute per model; a RAG answer uses 1,000–1,500 tokens. The app handles this as follows:

* **Fallback chain** (`GROQ_FALLBACK_MODELS`, default `gpt-oss-120b`, `qwen3.8-27b`, `gpt-oss-20b`): when a
  model reaches its daily limit, requests move to the next model, and the chat shows which model answered.
  This roughly triples daily capacity.
* Per-minute 429s with a short `retry-after` are waited out and retried on the same model.
* The relevance judge uses a different model (`qwen3.8-27b`), but it is still one request per unlabelled
  question. Untick "LLM judge" in the chat to save quota.
* `rag_eval --generate N` pins a single model (metrics never mix models), paces itself under
  `GROQ_TOKENS_PER_MINUTE` so the latency it records is not rate-limiter waiting, and stops cleanly at the
  daily limit.

## Project structure

```
rag/                         production RAG app (served at /)
  pipeline/
    config.py                settings → RagSettings, per-model query/document prefixes
    datasets.py              SQuAD download, corpus/question files, gold lookup
    chunking.py              recursive splitter, deterministic point ids, title headers
    embedders.py             fastembed dense / BM25 / cross-encoder, warm-up
    store.py                 Qdrant collection, upsert, dense or hybrid (RRF) search, filters
    ingest.py                batched ingestion with per-stage timings (SQuAD and uploads)
    retrieval.py             embed → search → rerank
    generation.py            Groq answer generation with citations
    judge.py                 LLM relevance judge (pooled precision/recall)
    metrics.py               precision/recall/MRR/AP/nDCG, SQuAD EM/F1, percentiles
    service.py               one question end to end, logged to QueryLog
    evaluation.py            offline evaluation runs (EvalRun)
  management/commands/       rag_download_squad, rag_ingest_squad, rag_eval, rag_benchmark_embeddings, rag_copy_store
scripts/qdrant_local.sh      local Qdrant server without Docker
  templates/rag/workspace.html  chat + dashboard (single page)
chat/                        original single-PDF chat, now at /legacy/
```

Run the tests with `python manage.py test rag chat`.

## Legacy PDF chat (`/legacy/`)

The original per-PDF chat (FAISS index per document, configurable LLM, embedding and chunking
providers) still works at `/legacy/`. It needs `RAG_CREDENTIAL_ENCRYPTION_KEY` to save provider keys:
generate one with `python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"`.

### LLM settings

The LLM settings panel supports Gemini, OpenAI, Anthropic, and Groq. Choose a
provider and model (or enter a custom model), set generation options, test the
connection, and save it. Select a saved configuration in the chat header to
use it for answers; the legacy model selector remains available. Testing a
connection makes a real provider request and may incur charges.

Saved LLM and hosted embedding credentials are encrypted at rest. Anonymous configurations belong to
the current browser session and transfer to the account when that user logs
in. Clearing session keys or logging out deletes remaining anonymous
configurations; expired anonymous configurations can be removed by scheduling
`python manage.py cleanup_rag_sessions`. Saved account configurations remain
after logout. Clear a saved credential in the panel to disable its configuration.
The existing Gemini/OpenAI session keys remain separate from saved
configurations and support the legacy embeddings path. Authenticated users
continue to use the server's `GOOGLE_API_KEY` for legacy embeddings.

### Embedding settings

Configure local Sentence Transformers, Gemini, or OpenAI embeddings in the
embedding panel. Local models require no embedding API key; their first use
downloads model weights and may be slow. Choose CPU or CUDA, optionally specify
a model revision, and test to measure the actual dimension. The listed
dimensions are indicative only. For reproducible local weights, use a fixed
model commit rather than a moving branch or tag.

Select an embedding configuration when uploading, then select matching
settings in the chat header when querying that document. Configured indexes
store embedding identity and measured dimension in `embedding.json`; mismatched
or missing metadata is rejected rather than silently mixing vectors. Existing
indexes continue to use legacy embeddings; full index manifests and reindexing
are planned for a later milestone. Local embeddings still require an LLM
configuration or legacy LLM credentials to generate answers.

### Chunking and preview

The PDF UI supports recursive character, character, Hugging Face token,
sentence-group, and semantic chunking. Save settings, select them at upload,
and use **Preview chunks** to see example text, the count, and character-size
statistics before indexing. Token sizes are measured in tokenizer tokens;
sentence overlap is measured in sentences. Separator options use JSON, for
example `{"separators":["\n\n","\n"," ",""]}` for recursive splitting or
`{"separator":"\n\n"}` for character splitting. A tokenizer may download on
first use.

Sentence and semantic splitting require NLTK `punkt_tab` data. For a local
installation, choose a private data directory and run:

```bash
mkdir -p "$HOME/.simple-rag-nltk"
chmod 700 "$HOME/.simple-rag-nltk"
export NLTK_DATA="$HOME/.simple-rag-nltk"
python -m nltk.downloader -d "$NLTK_DATA" punkt_tab
```

Set `NLTK_DATA` whenever starting the app. The Docker image includes this
data. Semantic chunking splits where adjacent sentence cosine similarity is
below the configured threshold and enforces the character-size limit.
Semantic preview embeds every sentence for exact boundaries and can incur API
charges; other previews do not generate embeddings. Newly indexed documents
also record their effective settings in `chunking.json`. Markdown header
splitting is implemented in the service but is not offered for PDF uploads.

## 📝 License
MIT. SQuAD is distributed under CC BY-SA 4.0.
