"""One question through the full pipeline, with per-stage latency and
retrieval quality, persisted to QueryLog for the dashboard.

Quality metrics come from SQuAD ground truth when the question is a labelled
SQuAD dev question, otherwise (optionally) from the LLM relevance judge. The
judge runs in the background and never delays the answer: if it is still
working when the answer is ready, the result says ``quality_pending`` and the
scores are written to the QueryLog when they arrive. ``total_ms`` is therefore
the latency a user actually waits for an answer.
"""
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

from django.db import connection

from rag.models import QueryLog

from . import store
from .config import get_settings
from .datasets import lookup_gold
from .generation import GenerationError, generate_answer, redact
from .judge import judge_relevance
from .metrics import answer_metrics, gold_relevance, gold_retrieval_metrics, retrieval_metrics
from .retrieval import retrieve
from .timing import StageTimer

logger = logging.getLogger(__name__)

JUDGE_POOL = 10
_JUDGE_THREAD = 'rag-judge'
_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix=_JUDGE_THREAD)


def _metric_fields(metrics):
    """Metric names as computed -> QueryLog columns."""
    return {
        'precision_at_k': metrics.get('precision_at_k'), 'recall_at_k': metrics.get('recall_at_k'),
        'mrr': metrics.get('mrr'), 'context_precision': metrics.get('context_precision'),
        'ndcg_at_k': metrics.get('ndcg_at_k'), 'answer_f1': metrics.get('f1'),
        'answer_exact_match': metrics.get('exact_match'),
    }


def _save_judgement(log_id, future, judge_timer, k):
    """Write a finished judgement to its QueryLog. ``judge_ms`` is always set,
    even on failure: that is what marks the scoring as finished."""
    try:
        log = QueryLog.objects.get(pk=log_id)
        log.judge_ms = judge_timer.get('judge') or 0
        try:
            judged = future.result()
        except Exception as exc:  # judging is best effort; the answer still stands
            log.error = log.error or redact(exc)[:2000]
        else:
            log.metric_source = 'llm_judge'
            for field, value in _metric_fields(retrieval_metrics(judged[:len(log.retrieved)], sum(judged), k)).items():
                setattr(log, field, value)
            log.retrieved = [{**row, 'relevant': relevant} for row, relevant in zip(log.retrieved, judged)]
        log.save()
    except Exception:
        logger.exception('Could not store the judgement for query %s', log_id)
    finally:
        # Pool threads outlive requests; do not leave their DB connection open.
        if threading.current_thread().name.startswith(_JUDGE_THREAD):
            connection.close()


def query_quality(log):
    """Scores of a stored query, in the shape ``answer_question`` returns them."""
    relevance = [row.get('relevant') for row in log.retrieved]
    scored = bool(log.metric_source)
    return {
        'quality_pending': not scored and log.judge_ms is None,
        'metric_source': log.metric_source or None,
        'judge_ms': log.judge_ms,
        'metrics': {
            'precision_at_k': log.precision_at_k, 'recall_at_k': log.recall_at_k,
            'hit_at_k': float(any(relevance)), 'mrr': log.mrr,
            'context_precision': log.context_precision, 'ndcg_at_k': log.ndcg_at_k,
        } if scored else {},
        'relevance': relevance,
        'error': log.error or None,
    }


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

    stages = timer.rounded()
    log = QueryLog.objects.create(
        owner=owner, scope=scope, question=question[:4000], mode=mode, top_k=k,
        embedding_model=config.embedding_model, llm_model=generation['model'] if generation else '',
        embed_ms=stages.get('embed'), search_ms=stages.get('search'), rerank_ms=stages.get('rerank'),
        retrieval_ms=retrieval_ms, generate_ms=stages.get('generate'),
        total_ms=total_ms if generation else None,
        prompt_tokens=generation['prompt_tokens'] if generation else None,
        completion_tokens=generation['completion_tokens'] if generation else None,
        metric_source=metric_source, **_metric_fields(metrics),
        answer=generation['answer'] if generation else '',
        retrieved=[
            {'doc_id': c.doc_id, 'score': c.score, 'rerank_score': c.rerank_score, 'relevant': relevant}
            for c, relevant in zip(top, relevance)
        ],
        error=error[:2000],
    )
    if judge_future is not None:
        # Runs in the judge thread when it finishes, or right here if it already has.
        judge_future.add_done_callback(lambda future: _save_judgement(log.pk, future, judge_timer, k))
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
            'total': round(total_ms, 2),
        },
        'quality_pending': judge_future is not None,
        'metric_source': metric_source or None,
        'metrics': metrics,
        'gold_answers': gold['answers'] if gold else None,
        'mode': mode, 'k': k, 'scope': scope,
        'sources': [
            {**chunk.to_dict(max_chars=700), 'rank': rank, 'relevant': relevance[rank - 1]}
            for rank, chunk in enumerate(top, start=1)
        ],
    }
