"""Qdrant vector store: one collection per embedding model, holding a named
dense vector plus a BM25 sparse vector (IDF computed by Qdrant) for hybrid
search.

Set ``QDRANT_URL`` (a Qdrant server, or the Qdrant Cloud free tier with
``QDRANT_API_KEY``) in production. Without it, Qdrant runs embedded in this
process with data under ``QDRANT_PATH``: good for local development, but only
one process may open that folder at a time.
"""
import atexit
import threading
from functools import lru_cache

from qdrant_client import QdrantClient, models

from .config import get_settings

DENSE = 'dense'
SPARSE = 'bm25'
KEYWORD_FIELDS = ('source', 'owner', 'doc_id')

_LOCAL_LOCK = threading.RLock()


class _Guarded:
    """Serialises calls to the embedded client, which is not thread-safe."""

    def __init__(self, client, lock):
        self._client, self._lock = client, lock

    def __getattr__(self, name):
        attribute = getattr(self._client, name)
        if not callable(attribute):
            return attribute

        def call(*args, **kwargs):
            with self._lock:
                return attribute(*args, **kwargs)
        return call


@lru_cache(maxsize=1)
def get_client():
    config = get_settings()
    if config.qdrant_url:
        return QdrantClient(url=config.qdrant_url, api_key=config.qdrant_api_key or None, timeout=30)
    client = QdrantClient(path=config.qdrant_path)
    # Close while the interpreter is still intact: the client's own __del__ runs
    # too late at shutdown and prints a spurious ImportError traceback.
    atexit.register(client.close)
    return _Guarded(client, _LOCAL_LOCK)


def is_embedded():
    return not get_settings().qdrant_url


def collection_exists(name, client=None):
    return (client or get_client()).collection_exists(name)


def _check_dimension(client, name, dimension):
    existing = client.get_collection(name).config.params.vectors[DENSE].size
    if existing != dimension:
        raise ValueError(
            f'Collection {name} stores {existing}-d vectors but the model produces {dimension}-d. '
            'Re-run ingestion with --recreate.'
        )


def ensure_collection(name, dimension, recreate=False, client=None, payload_indexes=None):
    client = client or get_client()
    if payload_indexes is None:
        payload_indexes = not is_embedded()
    if recreate and client.collection_exists(name):
        client.delete_collection(name)
    if client.collection_exists(name):
        _check_dimension(client, name, dimension)
        return False
    try:
        client.create_collection(
            collection_name=name,
            vectors_config={DENSE: models.VectorParams(size=dimension, distance=models.Distance.COSINE)},
            sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
    except Exception:
        # Two first uploads can race here; whoever loses uses the winner's collection.
        if not client.collection_exists(name):
            raise
        _check_dimension(client, name, dimension)
        return False
    if payload_indexes:
        for field in KEYWORD_FIELDS:
            client.create_payload_index(name, field, models.PayloadSchemaType.KEYWORD)
    return True


def upsert_chunks(name, chunks, dense_vectors, sparse_vectors, client=None):
    points = [
        models.PointStruct(
            id=chunk.point_id,
            vector={
                DENSE: dense,
                SPARSE: models.SparseVector(indices=sparse.indices.tolist(), values=sparse.values.tolist()),
            },
            payload=chunk.payload(),
        )
        for chunk, dense, sparse in zip(chunks, dense_vectors, sparse_vectors)
    ]
    (client or get_client()).upsert(collection_name=name, points=points, wait=True)


def build_filter(source=None, owner=None, doc_ids=None):
    must = []
    if source:
        must.append(models.FieldCondition(key='source', match=models.MatchValue(value=source)))
    if owner is not None:
        must.append(models.FieldCondition(key='owner', match=models.MatchValue(value=owner)))
    if doc_ids:
        must.append(models.FieldCondition(key='doc_id', match=models.MatchAny(any=list(doc_ids))))
    return models.Filter(must=must) if must else None


def search(name, *, dense_vector, sparse_vector=None, limit, query_filter=None, client=None):
    client = client or get_client()
    if sparse_vector is None:
        response = client.query_points(
            collection_name=name, query=dense_vector, using=DENSE, limit=limit,
            query_filter=query_filter, with_payload=True,
        )
        return response.points
    sparse = models.SparseVector(
        indices=sparse_vector.indices.tolist(), values=sparse_vector.values.tolist(),
    )
    response = client.query_points(
        collection_name=name,
        prefetch=[
            models.Prefetch(query=dense_vector, using=DENSE, limit=limit, filter=query_filter),
            models.Prefetch(query=sparse, using=SPARSE, limit=limit, filter=query_filter),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=limit, with_payload=True,
    )
    return response.points


def count(name, query_filter=None, client=None):
    client = client or get_client()
    if not client.collection_exists(name):
        return 0
    return client.count(collection_name=name, count_filter=query_filter, exact=True).count


def delete_where(name, query_filter, client=None):
    client = client or get_client()
    if client.collection_exists(name):
        client.delete(collection_name=name, points_selector=models.FilterSelector(filter=query_filter), wait=True)
