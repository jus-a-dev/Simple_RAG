from time import perf_counter

from django.core.management.base import BaseCommand, CommandError
from qdrant_client import QdrantClient

from rag.pipeline import store
from rag.pipeline.config import get_settings


class Command(BaseCommand):
    help = ('Copy collections (vectors and payloads) between Qdrant stores, e.g. from the embedded dev store '
            'to a Qdrant server or Qdrant Cloud, without re-embedding anything.')

    def add_arguments(self, parser):
        parser.add_argument('--from-path', help='Embedded store folder (default: QDRANT_PATH).')
        parser.add_argument('--from-url')
        parser.add_argument('--to-url', required=True)
        parser.add_argument('--to-api-key', default='')
        parser.add_argument('--collections', help='Comma list; default: every collection in the source.')
        parser.add_argument('--batch-size', type=int, default=512)
        parser.add_argument('--recreate', action='store_true', help='Drop target collections first.')

    def handle(self, *args, **options):
        config = get_settings()
        source = (QdrantClient(url=options['from_url']) if options['from_url']
                  else QdrantClient(path=options['from_path'] or config.qdrant_path))
        target = QdrantClient(url=options['to_url'], api_key=options['to_api_key'] or None, timeout=60)
        names = ([n.strip() for n in options['collections'].split(',') if n.strip()] if options['collections']
                 else [c.name for c in source.get_collections().collections])
        if not names:
            raise CommandError('The source store has no collections.')
        for name in names:
            started = perf_counter()
            dimension = source.get_collection(name).config.params.vectors[store.DENSE].size
            store.ensure_collection(name, dimension, recreate=options['recreate'], client=target, payload_indexes=True)
            copied, offset = 0, None
            while True:
                points, offset = source.scroll(name, limit=options['batch_size'], offset=offset,
                                               with_payload=True, with_vectors=True)
                if points:
                    target.upsert(name, points=[
                        {'id': p.id, 'vector': p.vector, 'payload': p.payload} for p in points
                    ], wait=True)
                    copied += len(points)
                    self.stdout.write(f'  {name}: {copied}', ending='\r')
                    self.stdout.flush()
                if offset is None:
                    break
            self.stdout.write(self.style.SUCCESS(
                f'{name}: copied {copied} points in {perf_counter() - started:.1f}s '
                f'(target now holds {target.count(name, exact=True).count})'
            ))
        source.close()
