"""Offline evaluation on held-out SQuAD dev questions.

Retrieval metrics are computed for every sampled question with ground-truth
labels, so they cost nothing. Answer metrics (EM / F1 / answer-contains) need
one Groq call per question, so only the first ``generate_n`` questions are
generated to stay inside free-tier limits.
"""
from time import perf_counter

from django.utils import timezone

from rag.models import EvalRun, IngestionRun

from .config import get_settings
from .datasets import iter_passages, sample_questions
from .generation import GenerationError, TokenBudget, generate_answer
from .metrics import answer_metrics, gold_retrieval_metrics, latency_summary, mean, recall_at_k
from .retrieval import retrieve
from .timing import StageTimer

RECALL_CUTOFFS = (1, 3, 5, 10)
RETRIEVAL_FIELDS = ('precision_at_k', 'recall_at_k', 'hit_at_k', 'mrr', 'context_precision', 'ndcg_at_k')
ANSWER_FIELDS = ('exact_match', 'f1', 'answer_contains')
LATENCY_FIELDS = ('embed_ms', 'search_ms', 'rerank_ms', 'retrieval_ms', 'generate_ms', 'total_ms')


class EvaluationError(RuntimeError):
    pass


def corpus_context_ids(config):
    run = IngestionRun.objects.filter(
        source='squad', collection=config.collection, status='COMPLETED',
    ).first()
    if run is None:
        raise EvaluationError(
            f'No completed SQuAD ingestion for {config.collection}. Run: python manage.py rag_ingest_squad'
        )
    return run, {p['id'] for p in iter_passages(config.dataset_dir, limit=run.config.get('limit'))}


def _generate_paced(question, top, config, timer, budget, estimate):
    """Wait for token budget, then generate on the configured model only.
    Per-minute 429s are retried inside generation.complete; a daily limit
    raises GenerationError and ends generation for the run."""
    waited = budget.wait(estimate)
    result = generate_answer(question, top, timer=timer, config=config, fallback=False)
    budget.record(result['total_tokens'] or estimate)
    result['rate_limit_wait_s'] = waited
    return result


def run_eval(*, n=300, k=5, mode='hybrid_rerank', generate_n=0, seed=13, candidates=None, config=None, progress=None):
    config = config or get_settings()
    candidates = candidates or config.candidates
    ingestion, context_ids = corpus_context_ids(config)
    questions = sample_questions(config.dataset_dir, n, seed=seed, allowed_context_ids=context_ids)
    if not questions:
        raise EvaluationError('No labelled questions available; run rag_download_squad first.')
    run = EvalRun.objects.create(
        mode=mode, top_k=k, candidates=candidates, embedding_model=config.embedding_model,
        reranker_model=config.reranker_model if mode == 'hybrid_rerank' else '',
        llm_model=config.groq_model if generate_n else '', corpus_size=ingestion.documents,
        questions=len(questions),
    )
    query_filter = None  # the corpus collection holds only SQuAD passages
    depth = max(k, max(RECALL_CUTOFFS))
    rows, generation_disabled = [], ''
    budget, estimate = TokenBudget(config.groq_tokens_per_minute), 2000
    try:
        for index, item in enumerate(questions):
            timer = StageTimer()
            started = perf_counter()
            ranked, _ = retrieve(
                item['question'], timer=timer, mode=mode, k=depth, candidates=candidates, query_filter=query_filter,
                config=config,
            )
            retrieval_ms = (perf_counter() - started) * 1000
            doc_ids = [chunk.doc_id for chunk in ranked]
            gold = {item['context_id']}
            row = {
                'id': item['id'], 'question': item['question'], 'gold_context_id': item['context_id'],
                'retrieved': doc_ids[:k],
                'gold_rank': next((r for r, d in enumerate(doc_ids, start=1) if d in gold), None),
                **gold_retrieval_metrics(doc_ids, gold, k),
                **{f'recall_at_{c}': recall_at_k([d in gold for d in doc_ids], 1, c) for c in RECALL_CUTOFFS},
                'embed_ms': timer.get('embed'), 'search_ms': timer.get('search'),
                'rerank_ms': timer.get('rerank'), 'retrieval_ms': retrieval_ms,
            }
            if index < generate_n and not generation_disabled:
                try:
                    result = _generate_paced(item['question'], ranked[:k], config, timer, budget, estimate)
                    if result['total_tokens']:
                        estimate = max(estimate, result['total_tokens'])
                    row.update(answer=result['answer'], gold_answers=item['answers'],
                               total_tokens=result['total_tokens'], rate_limit_wait_s=result['rate_limit_wait_s'],
                               **answer_metrics(result['answer'], item['answers']),
                               generate_ms=timer.get('generate'), total_ms=retrieval_ms + timer.get('generate'))
                    run.generated += 1
                except GenerationError as exc:
                    generation_disabled = str(exc)
            rows.append(row)
            if progress:
                progress(index + 1, len(questions), row)
    except Exception as exc:
        run.status, run.error, run.finished_at = 'FAILED', f'{type(exc).__name__}: {exc}', timezone.now()
        run.per_question = rows
        run.save()
        raise

    metrics = {field: mean(r.get(field) for r in rows) for field in RETRIEVAL_FIELDS}
    metrics.update({f'recall_at_{c}': mean(r[f'recall_at_{c}'] for r in rows) for c in RECALL_CUTOFFS})
    generated = [r for r in rows if 'f1' in r]
    metrics.update({field: mean(r[field] for r in generated) for field in ANSWER_FIELDS})
    run.metrics = metrics
    run.latency = {
        field.removesuffix('_ms'): latency_summary([r.get(field) for r in rows]) for field in LATENCY_FIELDS
    }
    run.per_question = rows
    run.error = f'Generation stopped: {generation_disabled}' if generation_disabled else ''
    run.status, run.finished_at = 'COMPLETED', timezone.now()
    run.save()
    return run
