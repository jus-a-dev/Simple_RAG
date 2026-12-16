import google.generativeai as genai
from django.conf import settings
import logging

from .services import embedding_factory, pipeline

logger = logging.getLogger(__name__)

def list_gemini_models(api_key=None):
    """
    Lists available Gemini models that support content generation.
    """
    api_key = api_key or getattr(settings, 'GOOGLE_API_KEY', None)
    if not api_key:
        return [
            {'name': 'models/gemini-1.5-flash', 'display_name': 'Gemini 1.5 Flash (Default)'},
            {'name': 'models/gemini-1.5-pro', 'display_name': 'Gemini 1.5 Pro'},
        ]
    
    try:
        genai.configure(api_key=api_key)
        models = []
        for m in genai.list_models():
            if 'generateContent' in m.supported_generation_methods and m.name.startswith('models/gemini'):
                display_name = m.display_name
                if not display_name or display_name == m.name:
                    display_name = m.name.replace('models/', '').replace('-', ' ').title()
                
                models.append({
                    'name': m.name,
                    'display_name': display_name
                })
        
        models.sort(key=lambda x: x['name'], reverse=True)
        return models if models else [
            {'name': 'models/gemini-1.5-flash', 'display_name': 'Gemini 1.5 Flash'},
            {'name': 'models/gemini-1.5-pro', 'display_name': 'Gemini 1.5 Pro'},
        ]
    except Exception as e:
        logger.error(f"Error listing Gemini models: {str(e)}")
        return [
            {'name': 'models/gemini-1.5-flash', 'display_name': 'Gemini 1.5 Flash'},
            {'name': 'models/gemini-1.5-pro', 'display_name': 'Gemini 1.5 Pro'},
        ]

def get_embeddings(gemini_key=None, openai_key=None):
    """Compatibility wrapper for embedding selection."""
    return embedding_factory.get_embeddings(gemini_key=gemini_key, openai_key=openai_key)

def process_pdf(file_path, vector_store_path, gemini_key=None, openai_key=None, embeddings=None,
                chunking=None, document_id=None):
    """Compatibility wrapper for document ingestion."""
    kwargs = {'gemini_key': gemini_key, 'openai_key': openai_key}
    if embeddings is not None:
        kwargs['embeddings'] = embeddings
    if chunking is not None:
        kwargs['chunking'] = chunking
    if document_id is not None:
        kwargs['document_id'] = document_id
    return pipeline.process_pdf(file_path, vector_store_path, **kwargs)

def get_answer(query, vector_store_path, model_name="models/gemini-1.5-flash", gemini_key=None, openai_key=None, llm=None, embeddings=None):
    """Compatibility wrapper for question answering."""
    kwargs = {'model_name': model_name, 'gemini_key': gemini_key, 'openai_key': openai_key}
    if llm is not None:
        kwargs['llm'] = llm
    if embeddings is not None:
        kwargs['embeddings'] = embeddings
    return pipeline.get_answer(query, vector_store_path, **kwargs)

def validate_key(key_type, key):
    """
    Validates the provided API key by making a simple request.
    """
    try:
        if key_type == 'gemini':
            genai.configure(api_key=key)
            genai.list_models()
            return True, "Gemini key is valid."
        elif key_type == 'openai':
            from openai import OpenAI
            client = OpenAI(api_key=key)
            client.models.list()
            return True, "OpenAI key is valid."
    except Exception as e:
        return False, str(e)
    return False, "Unknown key type."
