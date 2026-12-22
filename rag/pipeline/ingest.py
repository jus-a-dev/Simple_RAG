"""Ingestion pipeline: load -> chunk -> embed (dense + BM25) -> upsert.

Works in fixed-size batches so memory stays flat for any corpus size, records
per-stage timings in an IngestionRun, and uses deterministic point ids so a
re-run (or a resumed run) upserts instead of duplicating.
"""
import logging
from pathlib import Path
from time import perf_counter

from django.utils import timezone

from rag.models import IngestionRun

from . import embedders, store
from .chunking import chunk_document, make_splitter
from .config import get_settings
from .datasets import iter_passages
from .timing import StageTimer


logger = logging.getLogger(__name__)


class IngestionError(RuntimeError):
    pass


def _flush(collection, batch, config, timer, batch_size):
    texts = [chunk.embedding_text() for chunk in batch]
    with timer.stage('embed'):
        dense = embedders.embed_documents(texts, config.embedding_model, batch_size=batch_size)
    with timer.stage('sparse'):
        sparse = embedders.sparse_documents(texts, config.sparse_model)
    with timer.stage('upsert'):
        store.upsert_chunks(collection, batch, dense, sparse)


def _finish(run, timer, started, documents, chunks, status='COMPLETED', error=''):
    run.status = status
    run.documents = documents
    run.chunks = chunks
    run.load_ms = timer.get('load') or 0
    run.chunk_ms = timer.get('chunk') or 0
    run.embed_ms = timer.get('embed') or 0
    run.sparse_ms = timer.get('sparse') or 0
    run.upsert_ms = timer.get('upsert') or 0
    run.total_ms = (perf_counter() - started) * 1000
    run.error = error
    run.finished_at = timezone.now()
    run.save()


def ingest_squad(limit=None, batch_size=256, recreate=False, progress=None, config=None):
    config = config or get_settings()
    collection = config.collection
    run = IngestionRun.objects.create(
        source='squad', collection=collection, embedding_model=config.embedding_model,
        config={
            'limit': limit, 'batch_size': batch_size, 'chunk_size': config.chunk_size,
            'chunk_overlap': config.chunk_overlap, 'sparse_model': config.sparse_model,
            'vector_store': 'qdrant-embedded' if store.is_embedded() else 'qdrant-server',
        },
    )
    timer, started = StageTimer(), perf_counter()
    documents = chunk_count = 0
    try:
        store.ensure_collection(collection, embedders.embedding_dimension(config.embedding_model), recreate=recreate)
        splitter = make_splitter(config.chunk_size, config.chunk_overlap)
        batch = []
        passages = iter_passages(config.dataset_dir, limit=limit)
        while True:
            with timer.stage('load'):
                passage = next(passages, None)
            if passage is None:
                break
            with timer.stage('chunk'):
                batch.extend(chunk_document(
                    passage['id'], passage['text'], title=passage['title'], source='squad',
                    splitter=splitter, metadata={'split': passage['split']},
                ))
            documents += 1
            if len(batch) >= batch_size:
                _flush(collection, batch, config, timer, 64)
                chunk_count += len(batch)
                batch = []
                if progress:
                    progress(documents, chunk_count, timer)
        if batch:
            _flush(collection, batch, config, timer, 64)
            chunk_count += len(batch)
            if progress:
                progress(documents, chunk_count, timer)
    except Exception as exc:
        _finish(run, timer, started, documents, chunk_count, 'FAILED', f'{type(exc).__name__}: {exc}')
        raise
    _finish(run, timer, started, documents, chunk_count)
    return run


def load_upload(path):
    """Return a list of (page_number or None, text) for PDF/TXT/MD/DOCX files."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == '.pdf':
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        return [(number, page.extract_text() or '') for number, page in enumerate(reader.pages, start=1)]
    if suffix in ('.txt', '.md', '.markdown'):
        return [(None, path.read_text(encoding='utf-8', errors='replace'))]
    if suffix == '.docx':
        from docx import Document
        document = Document(str(path))
        return [(None, '\n\n'.join(paragraph.text for paragraph in document.paragraphs))]
    raise IngestionError('Only PDF, TXT, Markdown and DOCX files are supported.')


def ingest_upload(document, config=None):
    """Index one UploadedDocument into the uploads collection, scoped by owner."""
    config = config or get_settings()
    collection = config.upload_collection
    run = IngestionRun.objects.create(
        source='upload', collection=collection, embedding_model=config.embedding_model,
        config={'document': document.pk, 'chunk_size': config.chunk_size, 'chunk_overlap': config.chunk_overlap},
    )
    # Linked before indexing starts, so deletion always knows which collection to clean.
    document.ingestion = run
    document.save(update_fields=['ingestion'])
    timer, started = StageTimer(), perf_counter()
    chunks = []
    try:
        with timer.stage('load'):
            pages = load_upload(document.file.path)
        splitter = make_splitter(config.chunk_size, config.chunk_overlap)
        with timer.stage('chunk'):
            for page, text in pages:
                chunks.extend(chunk_document(
                    document.doc_id, text, title=document.title, source='upload', owner=document.owner,
                    splitter=splitter, metadata={'page': page}, start_index=len(chunks),
                ))
        if not chunks:
            raise IngestionError('No extractable text found (scanned PDFs need OCR first).')
        store.ensure_collection(collection, embedders.embedding_dimension(config.embedding_model))
        for start in range(0, len(chunks), 128):
            _flush(collection, chunks[start:start + 128], config, timer, 32)
    except Exception as exc:
        _finish(run, timer, started, 1, len(chunks), 'FAILED', f'{type(exc).__name__}: {exc}')
        # Batches upserted before the failure would otherwise stay searchable.
        try:
            store.delete_where(collection, store.build_filter(owner=document.owner, doc_ids=[document.doc_id]))
        except Exception:
            logger.exception('Could not remove the partial index of %s', document.doc_id)
        raise
    _finish(run, timer, started, 1, len(chunks))
    document.pages = len(pages)
    document.chunks = len(chunks)
    document.status = 'READY'
    document.save(update_fields=['pages', 'chunks', 'status'])
    return run
