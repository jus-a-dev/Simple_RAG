import json
from dataclasses import replace
from time import perf_counter

from django.core.management.base import BaseCommand

from rag.models import IngestionRun
from rag.pipeline import store
from rag.pipeline.config import get_settings
from rag.pipeline.datasets import load_questions
from rag.pipeline.evaluation import run_eval
from rag.pipeline.ingest import ingest_squad

DEFAULT_MODELS = (
    'BAAI/bge-small-en-v1.5',
    'ibm-granite/granite-embedding-small-english-r2',
    'nomic-ai/nomic-embed-text-v1.5-Q',
    'BAAI/bge-base-en-v1.5',
    'snowflake/snowflake-arctic-embed-m',
)


class Command(BaseCommand):
    help = ('Compare open-source embedding models on the SQuAD dev passages (dense retrieval only). '
            'Uses throwaway "bench" collections; stop the web server first when Qdrant is embedded.')

    def add_arguments(self, parser):
        parser.add_argument('models', nargs='*', default=DEFAULT_MODELS)
        parser.add_argument('--n', type=int, default=500, help='Questions per model.')
        parser.add_argument('--keep', action='store_true', help='Keep the bench collections and run records.')

    def handle(self, *args, **options):
        # Dev passages come first in the corpus file, so this limit is exactly the dev split.
        dev_passages = len({q['context_id'] for q in load_questions(str(get_settings().dataset_dir))})
        results = {}
        for model in options['models']:
            config = replace(get_settings(), embedding_model=model, collection_prefix='bench')
            started = perf_counter()
            ingestion = ingest_squad(limit=dev_passages, recreate=True, config=config)
            evaluation = run_eval(n=options['n'], k=5, mode='dense', config=config)
            m = evaluation.metrics
            results[model] = {
                'recall_at_1': m['recall_at_1'], 'recall_at_5': m['recall_at_5'],
                'recall_at_10': m['recall_at_10'], 'mrr': m['mrr'],
                'query_embed_p50_ms': evaluation.latency['embed']['p50'],
                'ingest_chunks_per_s': ingestion.chunks_per_second, 'seconds': perf_counter() - started,
            }
            self.stdout.write(f"{model:50s} R@1={m['recall_at_1']:.3f} R@5={m['recall_at_5']:.3f} "
                              f"R@10={m['recall_at_10']:.3f} MRR={m['mrr']:.3f} "
                              f"embed p50={evaluation.latency['embed']['p50']:.0f}ms")
            if not options['keep']:
                evaluation.delete()
                IngestionRun.objects.filter(pk=ingestion.pk).delete()
                store.get_client().delete_collection(config.collection)
        self.stdout.write(json.dumps(results, indent=1))
