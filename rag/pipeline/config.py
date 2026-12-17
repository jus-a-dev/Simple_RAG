"""Runtime configuration for the production RAG pipeline.

All values come from ``settings.RAG`` (see ``pdf_chat_project/settings.py``),
which in turn reads environment variables, so deployments can change models,
vector store location and Groq credentials without code changes.
"""
import re
from dataclasses import dataclass
from pathlib import Path

from django.conf import settings


BGE_QUERY_PREFIX = 'Represent this sentence for searching relevant passages: '

# (query prefix, document prefix) each embedding model was trained with.
# Models missing here are used without prefixes.
MODEL_PREFIXES = {
    'BAAI/bge-small-en-v1.5': (BGE_QUERY_PREFIX, ''),
    'BAAI/bge-base-en-v1.5': (BGE_QUERY_PREFIX, ''),
    'BAAI/bge-large-en-v1.5': (BGE_QUERY_PREFIX, ''),
    'snowflake/snowflake-arctic-embed-s': (BGE_QUERY_PREFIX, ''),
    'snowflake/snowflake-arctic-embed-m': (BGE_QUERY_PREFIX, ''),
    'snowflake/snowflake-arctic-embed-l': (BGE_QUERY_PREFIX, ''),
    'nomic-ai/nomic-embed-text-v1.5': ('search_query: ', 'search_document: '),
    'nomic-ai/nomic-embed-text-v1.5-Q': ('search_query: ', 'search_document: '),
    'ibm-granite/granite-embedding-small-english-r2': ('', ''),
}

RETRIEVAL_MODES = ('dense', 'hybrid', 'hybrid_rerank')


@dataclass(frozen=True)
class RagSettings:
    embedding_model: str
    sparse_model: str
    reranker_model: str
    qdrant_url: str
    qdrant_api_key: str
    qdrant_path: str
    collection_prefix: str
    groq_api_key: str
    groq_model: str
    judge_model: str
    reasoning_effort: str
    groq_tokens_per_minute: int
    fallback_models: tuple
    top_k: int
    candidates: int
    chunk_size: int
    chunk_overlap: int
    dataset_dir: Path
    model_cache_dir: Path
    max_upload_mb: int

    @property
    def groq_configured(self):
        return bool(self.groq_api_key)

    def collection_for(self, embedding_model=None):
        model = embedding_model or self.embedding_model
        slug = re.sub(r'[^a-z0-9]+', '_', model.lower()).strip('_')
        return f'{self.collection_prefix}__{slug}'

    @property
    def collection(self):
        """The SQuAD corpus collection."""
        return self.collection_for()

    @property
    def upload_collection(self):
        """User uploads live apart from the corpus, so rebuilding the corpus
        (--recreate) never deletes uploads and corpus search needs no filter."""
        return self.collection_for().replace(f'{self.collection_prefix}__', f'{self.collection_prefix}_uploads__', 1)


def get_settings():
    values = dict(getattr(settings, 'RAG', {}))
    data_dir = Path(getattr(settings, 'DATA_DIR', settings.BASE_DIR))
    return RagSettings(
        embedding_model=values.get('EMBEDDING_MODEL', 'snowflake/snowflake-arctic-embed-m'),
        sparse_model=values.get('SPARSE_MODEL', 'Qdrant/bm25'),
        reranker_model=values.get('RERANKER_MODEL', 'Xenova/ms-marco-MiniLM-L-6-v2'),
        qdrant_url=values.get('QDRANT_URL') or '',
        qdrant_api_key=values.get('QDRANT_API_KEY') or '',
        qdrant_path=values.get('QDRANT_PATH') or str(data_dir / 'qdrant'),
        collection_prefix=values.get('COLLECTION_PREFIX', 'rag'),
        groq_api_key=values.get('GROQ_API_KEY') or '',
        groq_model=values.get('GROQ_MODEL', 'openai/gpt-oss-20b'),
        judge_model=values.get('JUDGE_MODEL') or values.get('GROQ_MODEL', 'openai/gpt-oss-20b'),
        reasoning_effort=values.get('REASONING_EFFORT', 'low'),
        groq_tokens_per_minute=int(values.get('GROQ_TOKENS_PER_MINUTE', 7000)),
        fallback_models=tuple(values.get('FALLBACK_MODELS', ())),
        top_k=int(values.get('TOP_K', 5)),
        candidates=int(values.get('CANDIDATES', 20)),
        chunk_size=int(values.get('CHUNK_SIZE', 1200)),
        chunk_overlap=int(values.get('CHUNK_OVERLAP', 150)),
        dataset_dir=Path(values.get('DATASET_DIR') or data_dir / 'datasets'),
        model_cache_dir=Path(values.get('MODEL_CACHE_DIR') or data_dir / 'models'),
        max_upload_mb=int(values.get('MAX_UPLOAD_MB', 15)),
    )


def query_prefix(model):
    return MODEL_PREFIXES.get(model, ('', ''))[0]


def document_prefix(model):
    return MODEL_PREFIXES.get(model, ('', ''))[1]
