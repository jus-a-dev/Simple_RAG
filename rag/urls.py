from django.urls import path

from . import views

app_name = 'rag'

urlpatterns = [
    path('', views.workspace, name='workspace'),
    path('api/ask/', views.api_ask, name='ask'),
    path('api/queries/<int:pk>/quality/', views.api_query_quality, name='query_quality'),
    path('api/upload/', views.api_upload, name='upload'),
    path('api/documents/<int:pk>/delete/', views.api_delete_upload, name='delete_upload'),
    path('api/sample-question/', views.api_sample_question, name='sample_question'),
    path('api/metrics/', views.api_metrics, name='metrics'),
]
