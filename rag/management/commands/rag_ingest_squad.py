from time import perf_counter

from django.core.management.base import BaseCommand, CommandError

from rag.pipeline import embedders
from rag.pipeline.config import get_settings
from rag.pipeline.datasets import DatasetError, count_passages
from rag.pipeline.ingest import ingest_squad


class Command(BaseCommand):
    help = 'Chunk, embed (dense + BM25) and index the SQuAD corpus into Qdrant.'

    def add_arguments(self, parser):
        parser.add_argument('--limit', type=int, help='Index only the first N passages (dev passages come first).')
        parser.add_argument('--batch-size', type=int, default=256, help='Chunks per embed/upsert batch.')
        parser.add_argument('--recreate', action='store_true', help='Drop and rebuild the collection.')
        parser.add_argument('--embedding-model', help='Override RAG_EMBEDDING_MODEL (separate collection).')

    def handle(self, *args, **options):
        config = get_settings()
        if options['embedding_model']:
            from dataclasses import replace
            config = replace(config, embedding_model=options['embedding_model'])
        total = count_passages(config.dataset_dir)
        if not total:
            raise CommandError('Corpus not found. Run: python manage.py rag_download_squad')
        target = min(total, options['limit'] or total)
        self.stdout.write(
            f'Indexing {target} passages into {config.collection} with {config.embedding_model} '
            f'+ {config.sparse_model}'
        )
        started = perf_counter()
        embedders.dense_model(config.embedding_model)
        embedders.sparse_model(config.sparse_model)
        self.stdout.write(f'Models loaded in {perf_counter() - started:.1f}s')

        def progress(documents, chunks, timer):
            elapsed = perf_counter() - started
            self.stdout.write(
                f'  {documents}/{target} passages, {chunks} chunks, {chunks / elapsed:.0f} chunks/s', ending='\r',
            )
            self.stdout.flush()

        try:
            run = ingest_squad(
                limit=options['limit'], batch_size=options['batch_size'], recreate=options['recreate'],
                progress=progress, config=config,
            )
        except DatasetError as exc:
            raise CommandError(str(exc)) from exc
        self.stdout.write('')
        self.stdout.write(self.style.SUCCESS(
            f'Indexed {run.documents} passages as {run.chunks} chunks in {run.total_ms / 1000:.1f}s '
            f'({run.chunks_per_second:.0f} chunks/s). Stage ms: embed={run.embed_ms:.0f} '
            f'bm25={run.sparse_ms:.0f} upsert={run.upsert_ms:.0f} chunk={run.chunk_ms:.0f}'
        ))
