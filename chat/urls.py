from django.urls import path
from . import views

urlpatterns = [
    path('', views.index, name='index'),
    path('upload/', views.upload_pdf, name='upload_pdf'),
    path('ask/', views.ask_question, name='ask_question'),
    path('delete/<int:doc_id>/', views.delete_document, name='delete_document'),
    path('login/', views.login_view, name='login'),
    path('logout/', views.logout_view, name='logout'),
    path('validate-key/', views.validate_api_key, name='validate_api_key'),
    path('clear-keys/', views.clear_keys, name='clear_keys'),
    path('llm/save/', views.save_llm_config, name='save_llm_config'),
    path('llm/test/', views.test_llm_config, name='test_llm_config'),
    path('llm/<int:config_id>/clear/', views.clear_llm_credential, name='clear_llm_credential'),
    path('embeddings/save/', views.save_embedding_config, name='save_embedding_config'),
    path('embeddings/test/', views.test_embedding_config, name='test_embedding_config'),
    path('embeddings/<int:config_id>/clear/', views.clear_embedding_credential, name='clear_embedding_credential'),
    path('chunking/save/', views.save_chunking_config, name='save_chunking_config'),
    path('chunking/preview/', views.preview_chunks, name='preview_chunks'),
]
