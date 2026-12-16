from django.core.management.base import BaseCommand, CommandError

from rag.pipeline.config import get_settings
from rag.pipeline.datasets import DatasetError, download_squad


class Command(BaseCommand):
    help = 'Download SQuAD v1.1 (open source, CC BY-SA 4.0) and build the RAG corpus files.'

    def add_arguments(self, parser):
        parser.add_argument('--force', action='store_true', help='Download again even if cached.')

    def handle(self, *args, **options):
        config = get_settings()
        try:
            result = download_squad(config.dataset_dir, force=options['force'], log=self.stdout.write)
        except (OSError, DatasetError, ValueError) as exc:
            raise CommandError(f'SQuAD download failed: {exc}') from exc
        self.stdout.write(self.style.SUCCESS(
            f"Corpus ready: {result['passages']} passages, {result['questions']} labelled dev questions "
            f"in {result['path']}"
        ))
