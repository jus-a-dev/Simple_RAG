from dataclasses import asdict, dataclass

from . import embedders, store
from .config import RETRIEVAL_MODES, get_settings


@dataclass
class RetrievedChunk:
    point_id: str
    doc_id: str
    title: str
    text: str
    source: str
    chunk_index: int
    page: int | None
    score: float
    rerank_score: float | None = None

    def to_dict(self, max_chars=None):
        data = asdict(self)
        if max_chars and len(self.text) > max_chars:
            data['text'] = self.text[:max_chars].rstrip() + '…'
        return data


def _to_chunk(point):
    payload = point.payload or {}
    return RetrievedChunk(
        point_id=str(point.id), doc_id=payload.get('doc_id', ''), title=payload.get('title', ''),
        text=payload.get('text', ''), source=payload.get('source', ''),
        chunk_index=payload.get('chunk_index', 0), page=payload.get('page'), score=float(point.score),
    )


def retrieve(question, *, timer, mode='hybrid_rerank', k=None, candidates=None, query_filter=None,
             config=None, collection=None):
    """Return (top_k, pool). ``pool`` is the full ranked candidate list (top_k
    is its prefix), used to judge relevance beyond k for pooled recall."""
    config = config or get_settings()
    if mode not in RETRIEVAL_MODES:
        raise ValueError(f'Unknown retrieval mode {mode!r}.')
    k = k or config.top_k
    candidates = max(candidates or config.candidates, k)
    collection = collection or config.collection

    with timer.stage('embed'):
        dense = embedders.embed_query(question, config.embedding_model)
        sparse = embedders.sparse_query(question, config.sparse_model) if mode != 'dense' else None
    with timer.stage('search'):
        points = store.search(
            collection, dense_vector=dense, sparse_vector=sparse, query_filter=query_filter,
            limit=candidates,
        )
    pool = [_to_chunk(point) for point in points]
    if mode == 'hybrid_rerank' and pool:
        with timer.stage('rerank'):
            texts = [f'{c.title}\n\n{c.text}' if c.title else c.text for c in pool]
            scores = embedders.rerank(question, texts, config.reranker_model)
        for chunk, score in zip(pool, scores):
            chunk.rerank_score = float(score)
        pool.sort(key=lambda c: c.rerank_score, reverse=True)
    return pool[:k], pool
