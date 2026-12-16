"""Local, open-source models served through ONNX Runtime (fastembed).

No GPU, no torch and no paid API: dense embeddings, BM25 sparse vectors and the
cross-encoder reranker all run on CPU. Models download once into
``RAG['MODEL_CACHE_DIR']`` and are cached per process.
"""
import threading
from functools import lru_cache

from .config import document_prefix, get_settings, query_prefix

_LOCK = threading.Lock()


def _cache_dir():
    path = get_settings().model_cache_dir
    path.mkdir(parents=True, exist_ok=True)
    return str(path)


@lru_cache(maxsize=4)
def dense_model(name):
    from fastembed import TextEmbedding
    return TextEmbedding(model_name=name, cache_dir=_cache_dir())


@lru_cache(maxsize=2)
def sparse_model(name):
    from fastembed import SparseTextEmbedding
    return SparseTextEmbedding(model_name=name, cache_dir=_cache_dir())


@lru_cache(maxsize=2)
def reranker_model(name):
    from fastembed.rerank.cross_encoder import TextCrossEncoder
    return TextCrossEncoder(model_name=name, cache_dir=_cache_dir())


def embedding_dimension(name):
    return len(next(iter(dense_model(name).embed(['dimension probe']))))


def embed_documents(texts, model, batch_size=64):
    prefix = document_prefix(model)
    return [
        vector.tolist() for vector in
        dense_model(model).embed([prefix + t for t in texts], batch_size=batch_size)
    ]


def embed_query(text, model):
    with _LOCK:
        return next(iter(dense_model(model).embed([query_prefix(model) + text]))).tolist()


def sparse_documents(texts, model, batch_size=256):
    return list(sparse_model(model).embed(texts, batch_size=batch_size))


def sparse_query(text, model):
    with _LOCK:
        return next(iter(sparse_model(model).query_embed(text)))


def rerank(query, texts, model):
    with _LOCK:
        return list(reranker_model(model).rerank(query, texts))


def warm_up(config=None):
    config = config or get_settings()
    embed_query('warm up', config.embedding_model)
    sparse_query('warm up', config.sparse_model)
    rerank('warm up', ['warm up'], config.reranker_model)


_warm_started = threading.Event()


def warm_up_in_background():
    """Load the models once per process off the request path, so the first
    question does not pay the ~1 s cold start of the ONNX sessions."""
    if _warm_started.is_set():
        return
    _warm_started.set()

    def run():
        try:
            warm_up()
        except Exception:  # models download lazily; a failure here resurfaces on first use
            pass
    threading.Thread(target=run, name='rag-warm-up', daemon=True).start()
