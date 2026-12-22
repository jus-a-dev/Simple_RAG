import hashlib
import json
import logging
import random
import secrets
from pathlib import Path

from django.conf import settings
from django.http import JsonResponse
from django.shortcuts import get_object_or_404, render
from django.views.decorators.http import require_GET, require_POST

from .models import EvalRun, IngestionRun, QueryLog, UploadedDocument
from .pipeline import store
from .pipeline.embedders import warm_up_in_background
from .pipeline.config import RETRIEVAL_MODES, get_settings
from .pipeline.datasets import count_passages, load_questions
from .pipeline.ingest import IngestionError, ingest_upload
from .pipeline.metrics import latency_summary, mean
from .pipeline.service import answer_question, query_quality

logger = logging.getLogger(__name__)

OWNER_KEY = 'rag_owner'
ALLOWED_SUFFIXES = {'.pdf', '.txt', '.md', '.markdown', '.docx'}
STAGES = ('embed', 'search', 'rerank', 'retrieval', 'generate', 'total', 'judge')


def _owner(request):
    token = request.session.get(OWNER_KEY)
    if not token:
        token = secrets.token_urlsafe(24)
        request.session[OWNER_KEY] = token
    return hashlib.sha256(token.encode('utf-8')).hexdigest()


def _document_json(document):
    return {
        'id': document.pk, 'doc_id': document.doc_id, 'title': document.title, 'status': document.status,
        'pages': document.pages, 'chunks': document.chunks, 'error': document.error,
        'ingest_ms': document.ingestion.total_ms if document.ingestion else None,
    }


def workspace(request):
    config = get_settings()
    owner = _owner(request)
    if getattr(settings, 'RAG', {}).get('WARMUP', True):
        warm_up_in_background()
    return render(request, 'rag/workspace.html', {
        'documents': [_document_json(d) for d in UploadedDocument.objects.filter(owner=owner)],
        'modes': RETRIEVAL_MODES,
        'config': config,
        'corpus_ready': IngestionRun.objects.filter(source='squad', status='COMPLETED',
                                                    collection=config.collection).exists(),
    })


def _json_body(request):
    """The request's JSON object, or None if the body is anything else."""
    try:
        data = json.loads(request.body or b'{}')
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


@require_POST
def api_ask(request):
    data = _json_body(request)
    if data is None:
        return JsonResponse({'error': 'The request body must be a JSON object.'}, status=400)
    question = data.get('question')
    if not isinstance(question, str):
        return JsonResponse({'error': 'question must be a string.'}, status=400)
    question = question.replace('\x00', '').strip()  # PostgreSQL text cannot hold NUL
    scope = data.get('scope', 'corpus')
    mode = data.get('mode', 'hybrid_rerank')
    if not question or len(question) > 2000:
        return JsonResponse({'error': 'Ask a question of 1-2000 characters.'}, status=400)
    if scope not in ('corpus', 'uploads') or mode not in RETRIEVAL_MODES:
        return JsonResponse({'error': 'Invalid scope or retrieval mode.'}, status=400)
    try:
        k = int(data.get('k') or get_settings().top_k)
    except (TypeError, ValueError, OverflowError):
        return JsonResponse({'error': 'k must be a number.'}, status=400)
    if not 1 <= k <= 20:
        return JsonResponse({'error': 'k must be between 1 and 20.'}, status=400)
    owner = _owner(request)
    doc_id = None
    if scope == 'uploads' and data.get('document'):
        try:
            document_id = int(data['document'])
        except (TypeError, ValueError, OverflowError):
            return JsonResponse({'error': 'document must be a document id.'}, status=400)
        document = get_object_or_404(UploadedDocument, pk=document_id, owner=owner, status='READY')
        doc_id = document.doc_id
    try:
        result = answer_question(
            question, scope=scope, owner=owner, doc_id=doc_id, mode=mode, k=k,
            use_judge=bool(data.get('judge', True)),
        )
    except Exception:
        logger.exception('RAG question failed')
        return JsonResponse({'error': 'The pipeline failed on this question; see server logs.'}, status=500)
    return JsonResponse(result)


@require_GET
def api_query_quality(request, pk):
    """Judge scores arrive after the answer; the page polls this until they do."""
    return JsonResponse(query_quality(get_object_or_404(QueryLog, pk=pk, owner=_owner(request))))


@require_POST
def api_upload(request):
    config = get_settings()
    uploaded = request.FILES.get('file')
    if not uploaded:
        return JsonResponse({'error': 'Choose a file to upload.'}, status=400)
    if Path(uploaded.name).suffix.lower() not in ALLOWED_SUFFIXES:
        return JsonResponse({'error': 'Upload a PDF, TXT, Markdown or DOCX file.'}, status=400)
    if uploaded.size > config.max_upload_mb * 1024 * 1024:
        return JsonResponse({'error': f'Files are limited to {config.max_upload_mb} MB.'}, status=400)
    document = UploadedDocument.objects.create(
        owner=_owner(request), title=Path(uploaded.name).name[:255], file=uploaded,
    )
    try:
        ingest_upload(document, config=config)
    except IngestionError as exc:
        document.status, document.error = 'FAILED', str(exc)
        document.save(update_fields=['status', 'error'])
        return JsonResponse({'error': str(exc), 'document': _document_json(document)}, status=400)
    except Exception as exc:
        logger.exception('Upload ingestion failed')
        document.status, document.error = 'FAILED', f'{type(exc).__name__}: {exc}'
        document.save(update_fields=['status', 'error'])
        return JsonResponse({'error': 'Indexing failed; see server logs.', 'document': _document_json(document)},
                            status=500)
    document.refresh_from_db()
    run = document.ingestion
    return JsonResponse({
        'document': _document_json(document),
        'ingestion': {
            'total_ms': run.total_ms, 'load_ms': run.load_ms, 'chunk_ms': run.chunk_ms,
            'embed_ms': run.embed_ms, 'sparse_ms': run.sparse_ms, 'upsert_ms': run.upsert_ms,
        },
    })


@require_POST
def api_delete_upload(request, pk):
    owner = _owner(request)
    document = get_object_or_404(UploadedDocument, pk=pk, owner=owner)
    # Clean the collection it was indexed into: RAG_EMBEDDING_MODEL may have changed since.
    collection = document.ingestion.collection if document.ingestion else get_settings().upload_collection
    store.delete_where(collection, store.build_filter(owner=owner, doc_ids=[document.doc_id]))
    file = document.file
    document.delete()
    file.delete(save=False)
    return JsonResponse({'success': True})


@require_GET
def api_sample_question(request):
    questions = load_questions(str(get_settings().dataset_dir))
    if not questions:
        return JsonResponse({'error': 'Dataset not downloaded.'}, status=404)
    row = random.choice(questions)
    return JsonResponse({'question': row['question'], 'title': row['title']})


def _latency_stats(logs):
    return {stage: latency_summary([getattr(log, f'{stage}_ms') for log in logs]) for stage in STAGES}


def _quality_stats(logs, k):
    """Average quality of queries that used this k: precision@5 and precision@10
    are different metrics, so they are never averaged together."""
    quality = {}
    for source in ('gold', 'llm_judge'):
        rows = [log for log in logs if log.metric_source == source and log.top_k == k]
        quality[source] = {
            'n': len(rows),
            'precision_at_k': mean(r.precision_at_k for r in rows),
            'recall_at_k': mean(r.recall_at_k for r in rows),
            'mrr': mean(r.mrr for r in rows),
            'context_precision': mean(r.context_precision for r in rows),
            'ndcg_at_k': mean(r.ndcg_at_k for r in rows),
            'answer_f1': mean(r.answer_f1 for r in rows),
            'answer_exact_match': mean(r.answer_exact_match for r in rows),
        }
    return quality


def _quality_k(requested, available, default):
    """The k to report: the requested one, else the configured one, else the
    smallest k that has scored queries."""
    if requested.isdecimal() and int(requested) in available:
        return int(requested)
    return default if default in available or not available else available[0]


@require_GET
def api_metrics(request):
    config = get_settings()
    scope = request.GET.get('scope', 'all')
    # Aggregates cover everyone's queries, but question text and per-query rows
    # only ever go back to the visitor who asked. "uploads" means *my* documents.
    owner = _owner(request)
    queries = QueryLog.objects.all()
    if scope == 'corpus':
        queries = queries.filter(scope='corpus')
    elif scope == 'uploads':
        queries = queries.filter(scope='uploads', owner=owner)
    logs = list(queries[:500])
    available_k = sorted({log.top_k for log in logs if log.metric_source})
    quality_k = _quality_k(request.GET.get('k', ''), available_k, config.top_k)
    squad_run = IngestionRun.objects.filter(
        source='squad', status='COMPLETED', collection=config.collection,
    ).first()
    try:
        indexed_chunks = store.count(config.collection)
    except Exception as exc:  # e.g. the embedded store is locked by an ingestion process
        logger.warning('Qdrant count failed: %s', exc)
        indexed_chunks = None
    return JsonResponse({
        'config': {
            'embedding_model': config.embedding_model, 'sparse_model': config.sparse_model,
            'reranker_model': config.reranker_model, 'llm_model': config.groq_model,
            'judge_model': config.judge_model, 'collection': config.collection,
            'vector_store': 'Qdrant (embedded)' if store.is_embedded() else 'Qdrant (server)',
            'groq_configured': config.groq_configured, 'top_k': config.top_k,
            'candidates': config.candidates,
        },
        'corpus': {
            'dataset': 'SQuAD v1.1 (Wikipedia, CC BY-SA 4.0)',
            'passages_available': count_passages(config.dataset_dir),
            'documents': squad_run.documents if squad_run else 0,
            'chunks': squad_run.chunks if squad_run else 0,
            'indexed_chunks': indexed_chunks,
            'labelled_questions': len(load_questions(str(config.dataset_dir))),
            'ingestion': {
                'total_ms': squad_run.total_ms, 'embed_ms': squad_run.embed_ms, 'sparse_ms': squad_run.sparse_ms,
                'upsert_ms': squad_run.upsert_ms, 'chunk_ms': squad_run.chunk_ms, 'load_ms': squad_run.load_ms,
                'chunks_per_second': squad_run.chunks_per_second,
                'finished_at': squad_run.finished_at.isoformat() if squad_run.finished_at else None,
            } if squad_run else None,
        },
        'queries': {
            'count': len(logs),
            'latency': _latency_stats(logs),
            'quality': _quality_stats(logs, quality_k),
            'quality_k': quality_k,
            'available_k': available_k,
            'recent': [
                {
                    'id': log.id, 'at': log.created_at.isoformat(), 'scope': log.scope, 'mode': log.mode,
                    'question': log.question[:160], 'k': log.top_k,
                    'embed_ms': log.embed_ms, 'search_ms': log.search_ms, 'rerank_ms': log.rerank_ms,
                    'retrieval_ms': log.retrieval_ms, 'generate_ms': log.generate_ms, 'total_ms': log.total_ms,
                    'metric_source': log.metric_source, 'precision_at_k': log.precision_at_k,
                    'recall_at_k': log.recall_at_k, 'mrr': log.mrr, 'answer_f1': log.answer_f1,
                    'error': bool(log.error),
                }
                for log in queries.filter(owner=owner)[:100]
            ],
        },
        'evals': [
            {
                'id': run.id, 'at': run.created_at.isoformat(), 'mode': run.mode, 'k': run.top_k,
                'candidates': run.candidates,
                'embedding_model': run.embedding_model, 'reranker_model': run.reranker_model,
                'llm_model': run.llm_model, 'corpus_size': run.corpus_size, 'questions': run.questions,
                'generated': run.generated, 'metrics': run.metrics, 'latency': run.latency, 'note': run.error,
            }
            for run in EvalRun.objects.filter(status='COMPLETED').defer('per_question')[:30]
        ],
        'ingestions': [
            {
                'id': run.id, 'at': run.started_at.isoformat(), 'source': run.source,
                'embedding_model': run.embedding_model, 'documents': run.documents, 'chunks': run.chunks,
                'total_ms': run.total_ms, 'embed_ms': run.embed_ms, 'sparse_ms': run.sparse_ms,
                'upsert_ms': run.upsert_ms, 'chunks_per_second': run.chunks_per_second, 'status': run.status,
            }
            for run in IngestionRun.objects.all()[:20]
        ],
    })
