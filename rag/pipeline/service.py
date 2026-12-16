"""One question through the full pipeline, with per-stage latency and
retrieval quality, persisted to QueryLog for the dashboard.

Quality metrics come from SQuAD ground truth when the question is a labelled
SQuAD dev question, otherwise (optionally) from the LLM relevance judge. The
judge runs in parallel with generation and its time is reported separately,
so ``total_ms`` is the latency a user actually waits for an answer.
"""
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

from rag.models import QueryLog

from . import store
from .config import get_settings
from .datasets import lookup_gold
from .generation import GenerationError, generate_answer
from .judge import judge_relevance
from .metrics import answer_metrics, gold_relevance, gold_retrieval_metrics, retrieval_metrics
from .retrieval import retrieve
from .timing import StageTimer

JUDGE_POOL = 10
_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix='rag-judge')


def scope_target(scope, owner, doc_id=None, config=None):
    """(collection, filter) for a scope. Uploads are always filtered by owner."""
    config = config or get_settings()
    if scope == 'corpus':
        return config.collection, None
    return config.upload_collection, store.build_filter(owner=owner, doc_ids=[doc_id] if doc_id else None)


def answer_question(question, *, scope='corpus', owner='', doc_id=None, mode='hybrid_rerank', k=None,
                    use_judge=True, generate=True, config=None):
    config = config or get_settings()
    k = k or config.top_k
    timer = StageTimer()
    started = perf_counter()

    collection, query_filter = scope_target(scope, owner, doc_id, config)
    if not store.collection_exists(collection):
        top, pool = [], []
    else:
        top, pool = retrieve(
            question, timer=timer, mode=mode, k=k, query_filter=query_filter, config=config, collection=collection,
        )
    retrieval_ms = sum(timer.get(stage) or 0 for stage in ('embed', 'search', 'rerank'))

    gold = lookup_gold(config.dataset_dir, question) if scope == 'corpus' else None
    judge_timer, judge_future = StageTimer(), None
    if gold is None and use_judge and config.groq_configured and pool:
        judge_future = _EXECUTOR.submit(
            judge_relevance, question, pool[:max(JUDGE_POOL, k)], timer=judge_timer, config=config,
        )

    generation, error = None, ''
    if not generate:
        pass
    elif not top:
        error = 'No documents matched this scope. Upload a document or switch to the corpus.'
    else:
        try:
            generation = generate_answer(question, top, timer=timer, config=config)
        except GenerationError as exc:
            error = str(exc)
    total_ms = (perf_counter() - started) * 1000

    metric_source, metrics, relevance = '', {}, [None] * len(top)
    if gold is not None:
        metric_source = 'gold'
        metrics = gold_retrieval_metrics([c.doc_id for c in top], gold['context_ids'], k)
        relevance = gold_relevance([c.doc_id for c in top], gold['context_ids'])
        if generation:
            metrics.update(answer_metrics(generation['answer'], gold['answers']))
    elif judge_future is not None:
        try:
            judged = judge_future.result(timeout=90)
            relevance = judged[:len(top)]
            metrics = retrieval_metrics(relevance, sum(judged), k)
            metric_source = 'llm_judge'
        except Exception as exc:  # judging is best effort; the answer still stands
            error = error or str(exc)

    stages = timer.rounded()
    log = QueryLog.objects.create(
        owner=owner, scope=scope, question=question[:4000], mode=mode, top_k=k,
        embedding_model=config.embedding_model, llm_model=generation['model'] if generation else '',
        embed_ms=stages.get('embed'), search_ms=stages.get('search'), rerank_ms=stages.get('rerank'),
        retrieval_ms=retrieval_ms, generate_ms=stages.get('generate'),
        total_ms=total_ms if generation else None, judge_ms=judge_timer.get('judge'),
        prompt_tokens=generation['prompt_tokens'] if generation else None,
        completion_tokens=generation['completion_tokens'] if generation else None,
        metric_source=metric_source,
        precision_at_k=metrics.get('precision_at_k'), recall_at_k=metrics.get('recall_at_k'),
        mrr=metrics.get('mrr'), context_precision=metrics.get('context_precision'),
        ndcg_at_k=metrics.get('ndcg_at_k'), answer_f1=metrics.get('f1'),
        answer_exact_match=metrics.get('exact_match'),
        answer=generation['answer'] if generation else '',
        retrieved=[{'doc_id': c.doc_id, 'score': c.score, 'rerank_score': c.rerank_score} for c in top],
        error=error[:2000],
    )
    return {
        'id': log.pk,
        'answer': generation['answer'] if generation else None,
        'error': error or None,
        'llm_model': generation['model'] if generation else None,
        'tokens': {
            'prompt': generation['prompt_tokens'], 'completion': generation['completion_tokens'],
        } if generation else None,
        'latency_ms': {
            **stages, 'retrieval': round(retrieval_ms, 2),
            'total': round(total_ms, 2), 'judge': judge_timer.rounded().get('judge'),
        },
        'metric_source': metric_source or None,
        'metrics': metrics,
        'gold_answers': gold['answers'] if gold else None,
        'mode': mode, 'k': k, 'scope': scope,
        'sources': [
            {**chunk.to_dict(max_chars=700), 'rank': rank, 'relevant': relevance[rank - 1]}
            for rank, chunk in enumerate(top, start=1)
        ],
    }
