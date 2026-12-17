from django.db import models
from django.conf import settings
import os

class PDFDocument(models.Model):
    STATUS_CHOICES = [
        ('PENDING', 'Pending'),
        ('COMPLETED', 'Completed'),
        ('FAILED', 'Failed'),
    ]
    title = models.CharField(max_length=255)
    file = models.FileField(upload_to='pdfs/')
    uploaded_at = models.DateTimeField(auto_now_add=True)
    vector_store_path = models.CharField(max_length=500, blank=True, null=True)
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='PENDING')
    uses_configured_embeddings = models.BooleanField(default=False)

    def __str__(self):
        return self.title


class LLMProviderConfig(models.Model):
    user = models.ForeignKey(
        settings.AUTH_USER_MODEL, on_delete=models.CASCADE, null=True, blank=True,
        related_name='llm_provider_configs',
    )
    session_owner_hash = models.CharField(max_length=64, blank=True, db_index=True)
    session_expires_at = models.DateTimeField(null=True, blank=True)
    provider = models.CharField(max_length=32)
    model_name = models.CharField(max_length=255)
    encrypted_api_key = models.TextField(blank=True)
    temperature = models.FloatField(default=0.3)
    max_output_tokens = models.PositiveIntegerField(default=1024)
    is_active = models.BooleanField(default=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        constraints = [
            models.CheckConstraint(
                condition=(
                    models.Q(user__isnull=False, session_owner_hash='', session_expires_at__isnull=True)
                    | (
                        models.Q(user__isnull=True, session_expires_at__isnull=False)
                        & ~models.Q(session_owner_hash='')
                    )
                ),
                name='llm_config_one_owner',
            ),
        ]


class EmbeddingConfig(models.Model):
    user = models.ForeignKey(
        settings.AUTH_USER_MODEL, on_delete=models.CASCADE, null=True, blank=True,
        related_name='embedding_configs',
    )
    session_owner_hash = models.CharField(max_length=64, blank=True, db_index=True)
    session_expires_at = models.DateTimeField(null=True, blank=True)
    provider = models.CharField(max_length=32)
    model_name = models.CharField(max_length=255)
    model_revision = models.CharField(max_length=255, blank=True)
    dimensions = models.PositiveIntegerField(null=True, blank=True)
    device = models.CharField(max_length=8, default='cpu')
    normalize_embeddings = models.BooleanField(default=False)
    encrypted_api_key = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        constraints = [
            models.CheckConstraint(
                condition=(
                    models.Q(user__isnull=False, session_owner_hash='', session_expires_at__isnull=True)
                    | (
                        models.Q(user__isnull=True, session_expires_at__isnull=False)
                        & ~models.Q(session_owner_hash='')
                    )
                ),
                name='embedding_config_one_owner',
            ),
        ]


class ChunkingConfig(models.Model):
    user = models.ForeignKey(
        settings.AUTH_USER_MODEL, on_delete=models.CASCADE, null=True, blank=True,
        related_name='chunking_configs',
    )
    session_owner_hash = models.CharField(max_length=64, blank=True, db_index=True)
    session_expires_at = models.DateTimeField(null=True, blank=True)
    strategy = models.CharField(max_length=32)
    chunk_size = models.PositiveIntegerField(default=1000)
    chunk_overlap = models.PositiveIntegerField(default=200)
    tokenizer_name = models.CharField(max_length=255, blank=True)
    semantic_threshold = models.FloatField(default=0.5)
    sentence_group_size = models.PositiveIntegerField(default=3)
    additional_parameters = models.JSONField(default=dict, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        constraints = [
            models.CheckConstraint(
                condition=(
                    models.Q(user__isnull=False, session_owner_hash='', session_expires_at__isnull=True)
                    | (
                        models.Q(user__isnull=True, session_expires_at__isnull=False)
                        & ~models.Q(session_owner_hash='')
                    )
                ),
                name='chunking_config_one_owner',
            ),
        ]
