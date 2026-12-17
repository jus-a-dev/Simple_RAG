from django.conf import settings
from django.core.files.storage import FileSystemStorage
from django.db import models


def private_upload_storage():
    """Uploads belong to one visitor, so they live outside MEDIA_ROOT, which is
    served to everyone when DEBUG is on. No view hands these files out."""
    return FileSystemStorage(location=settings.PRIVATE_MEDIA_ROOT)


class IngestionRun(models.Model):
    STATUS = [('RUNNING', 'Running'), ('COMPLETED', 'Completed'), ('FAILED', 'Failed')]

    source = models.CharField(max_length=32)  # squad | upload
    collection = models.CharField(max_length=255)
    embedding_model = models.CharField(max_length=255)
    status = models.CharField(max_length=16, choices=STATUS, default='RUNNING')
    documents = models.PositiveIntegerField(default=0)
    chunks = models.PositiveIntegerField(default=0)
    # Milliseconds spent per stage, summed over all batches.
    load_ms = models.FloatField(default=0)
    chunk_ms = models.FloatField(default=0)
    embed_ms = models.FloatField(default=0)
    sparse_ms = models.FloatField(default=0)
    upsert_ms = models.FloatField(default=0)
    total_ms = models.FloatField(default=0)
    config = models.JSONField(default=dict, blank=True)
    error = models.TextField(blank=True)
    started_at = models.DateTimeField(auto_now_add=True)
    finished_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ['-started_at']

    @property
    def chunks_per_second(self):
        return self.chunks / (self.total_ms / 1000) if self.total_ms else None


class UploadedDocument(models.Model):
    STATUS = [('PROCESSING', 'Processing'), ('READY', 'Ready'), ('FAILED', 'Failed')]

    owner = models.CharField(max_length=64, db_index=True)
    title = models.CharField(max_length=255)
    file = models.FileField(upload_to='rag_uploads/', storage=private_upload_storage)
    status = models.CharField(max_length=16, choices=STATUS, default='PROCESSING')
    pages = models.PositiveIntegerField(default=0)
    chunks = models.PositiveIntegerField(default=0)
    ingestion = models.ForeignKey(IngestionRun, null=True, blank=True, on_delete=models.SET_NULL)
    error = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-created_at']

    @property
    def doc_id(self):
        return f'upload_{self.pk}'


class QueryLog(models.Model):
    METRIC_SOURCES = [('gold', 'SQuAD ground truth'), ('llm_judge', 'LLM judge'), ('', 'None')]

    created_at = models.DateTimeField(auto_now_add=True, db_index=True)
    owner = models.CharField(max_length=64, blank=True)
    scope = models.CharField(max_length=16)  # corpus | uploads
    question = models.TextField()
    mode = models.CharField(max_length=32)
    top_k = models.PositiveSmallIntegerField()
    embedding_model = models.CharField(max_length=255)
    llm_model = models.CharField(max_length=255, blank=True)
    # Latency per stage in milliseconds. retrieval_ms = embed + search + rerank.
    embed_ms = models.FloatField(null=True)
    search_ms = models.FloatField(null=True)
    rerank_ms = models.FloatField(null=True)
    retrieval_ms = models.FloatField(null=True)
    generate_ms = models.FloatField(null=True)
    total_ms = models.FloatField(null=True)
    judge_ms = models.FloatField(null=True)
    prompt_tokens = models.PositiveIntegerField(null=True)
    completion_tokens = models.PositiveIntegerField(null=True)
    metric_source = models.CharField(max_length=16, choices=METRIC_SOURCES, blank=True)
    precision_at_k = models.FloatField(null=True)
    recall_at_k = models.FloatField(null=True)
    mrr = models.FloatField(null=True)
    context_precision = models.FloatField(null=True)
    ndcg_at_k = models.FloatField(null=True)
    answer_f1 = models.FloatField(null=True)
    answer_exact_match = models.FloatField(null=True)
    answer = models.TextField(blank=True)
    retrieved = models.JSONField(default=list, blank=True)
    error = models.TextField(blank=True)

    class Meta:
        ordering = ['-created_at']


class EvalRun(models.Model):
    STATUS = [('RUNNING', 'Running'), ('COMPLETED', 'Completed'), ('FAILED', 'Failed')]

    created_at = models.DateTimeField(auto_now_add=True)
    finished_at = models.DateTimeField(null=True, blank=True)
    status = models.CharField(max_length=16, choices=STATUS, default='RUNNING')
    dataset = models.CharField(max_length=64, default='squad-v1.1-dev')
    mode = models.CharField(max_length=32)
    top_k = models.PositiveSmallIntegerField()
    candidates = models.PositiveSmallIntegerField(default=20)
    embedding_model = models.CharField(max_length=255)
    reranker_model = models.CharField(max_length=255, blank=True)
    llm_model = models.CharField(max_length=255, blank=True)
    corpus_size = models.PositiveIntegerField(default=0)
    questions = models.PositiveIntegerField(default=0)
    generated = models.PositiveIntegerField(default=0)
    metrics = models.JSONField(default=dict, blank=True)
    latency = models.JSONField(default=dict, blank=True)
    per_question = models.JSONField(default=list, blank=True)
    error = models.TextField(blank=True)

    class Meta:
        ordering = ['-created_at']
