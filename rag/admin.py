from django.contrib import admin

from .models import EvalRun, IngestionRun, QueryLog, UploadedDocument


@admin.register(IngestionRun)
class IngestionRunAdmin(admin.ModelAdmin):
    list_display = ('id', 'source', 'collection', 'status', 'documents', 'chunks', 'total_ms', 'started_at')
    list_filter = ('source', 'status')


@admin.register(UploadedDocument)
class UploadedDocumentAdmin(admin.ModelAdmin):
    list_display = ('id', 'title', 'status', 'pages', 'chunks', 'created_at')


@admin.register(QueryLog)
class QueryLogAdmin(admin.ModelAdmin):
    list_display = ('id', 'scope', 'mode', 'total_ms', 'retrieval_ms', 'metric_source', 'precision_at_k', 'created_at')
    list_filter = ('scope', 'mode', 'metric_source')


@admin.register(EvalRun)
class EvalRunAdmin(admin.ModelAdmin):
    list_display = ('id', 'mode', 'embedding_model', 'questions', 'generated', 'status', 'created_at')
    exclude = ('per_question',)
