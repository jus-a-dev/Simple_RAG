from django.core.management.base import BaseCommand
from django.utils import timezone

from chat.models import ChunkingConfig, EmbeddingConfig, LLMProviderConfig


class Command(BaseCommand):
    help = 'Delete expired anonymous RAG configurations.'

    def handle(self, *args, **options):
        count = 0
        for model in (LLMProviderConfig, EmbeddingConfig, ChunkingConfig):
            deleted, _ = model.objects.filter(
                user__isnull=True, session_expires_at__lte=timezone.now()
            ).delete()
            count += deleted
        self.stdout.write(f'Deleted {count} expired anonymous configurations.')
