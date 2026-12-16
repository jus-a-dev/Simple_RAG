import os
import shutil
import logging
import tempfile
from pathlib import Path
from django.shortcuts import render, redirect, get_object_or_404
from django.http import Http404, JsonResponse
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.decorators import login_required
from django.contrib import messages
from django.views.decorators.http import require_POST
from django.conf import settings
from .forms import ChunkingConfigurationForm, EmbeddingConfigurationForm, LLMConfigurationForm, PDFUploadForm
from .models import ChunkingConfig, EmbeddingConfig, LLMProviderConfig, PDFDocument
from .utils import process_pdf, get_answer, list_gemini_models, validate_key
from .services.configuration import (
    CredentialConfigurationError, SESSION_OWNER_KEY, decrypt_credential,
    delete_session_configs, encrypt_credential, owned_chunking_configs, owned_embedding_configs, owned_llm_configs, owner_values,
    transfer_session_configs,
)
from .services.chunking import ChunkingConfigurationError, DEFAULT_CHUNKING, PDF_STRATEGIES, split_documents
from .services.embedding_factory import EmbeddingConfigurationError, get_embedding_provider, get_embeddings
from .services.index_metadata import (
    EmbeddingCompatibilityError, validate_embedding_index, write_embedding_metadata,
)
from .services.ingestion import load_pdf
from .services.llm_factory import get_llm
from .services.provider_registry import EMBEDDING_PROVIDERS, PROVIDERS

logger = logging.getLogger(__name__)

def index(request):
    documents = PDFDocument.objects.all().order_by('-uploaded_at')
    form = PDFUploadForm()
    
    # Check if we should use server keys (admin logged in) or user keys
    use_server_keys = request.user.is_authenticated
    
    # If not admin, we might have keys in the session
    gemini_key = request.session.get('gemini_key')
    openai_key = request.session.get('openai_key')
    
    available_models = list_gemini_models(api_key=None if use_server_keys else gemini_key)
    
    # Add common OpenAI models if key is provided
    if openai_key:
        available_models.extend([
            {'name': 'gpt-4o', 'display_name': 'GPT-4o'},
            {'name': 'gpt-4-turbo', 'display_name': 'GPT-4 Turbo'},
            {'name': 'gpt-3.5-turbo', 'display_name': 'GPT-3.5 Turbo'},
        ])

    chunking_configs = list(owned_chunking_configs(request).order_by('-updated_at'))
    return render(request, 'chat/index.html', {
        'documents': documents, 
        'form': form,
        'available_models': available_models,
        'is_admin': request.user.is_authenticated,
        'has_gemini_key': bool(gemini_key),
        'has_openai_key': bool(openai_key),
        'llm_configs': owned_llm_configs(request).order_by('-updated_at'),
        'llm_providers': PROVIDERS,
        'embedding_configs': owned_embedding_configs(request).order_by('-updated_at'),
        'embedding_providers': EMBEDDING_PROVIDERS,
        'chunking_configs': chunking_configs,
        'chunking_config_data': [{'id': config.id, **_chunking_values(config)} for config in chunking_configs],
        'chunking_strategies': PDF_STRATEGIES,
    })

def login_view(request):
    if request.method == 'POST':
        username = request.POST.get('username')
        password = request.POST.get('password')
        user = authenticate(request, username=username, password=password)
        if user is not None:
            owner_token = request.session.get(SESSION_OWNER_KEY)
            login(request, user)
            transfer_session_configs(owner_token, user)
            request.session.pop(SESSION_OWNER_KEY, None)
            return redirect('index')
        else:
            return render(request, 'chat/login.html', {'error': 'Invalid credentials'})
    return render(request, 'chat/login.html')

def logout_view(request):
    delete_session_configs(request)
    logout(request)
    return redirect('index')

@require_POST
def validate_api_key(request):
    key_type = request.POST.get('key_type')
    key = request.POST.get('key')
    
    if not key:
        return JsonResponse({'success': False, 'error': 'Key is required'})
    
    success, message = validate_key(key_type, key)
    if success:
        # Save to session
        request.session[f'{key_type}_key'] = key
        return JsonResponse({'success': True, 'message': message})
    else:
        return JsonResponse({'success': False, 'error': message})

@require_POST
def clear_keys(request):
    if not request.user.is_authenticated:
        delete_session_configs(request)
    request.session.pop('gemini_key', None)
    request.session.pop('openai_key', None)
    return JsonResponse({'success': True})

def upload_pdf(request):
    if request.method == 'POST':
        form = PDFUploadForm(request.POST, request.FILES)
        if form.is_valid():
            # Check if user has permission (admin or has provided keys)
            gemini_key = request.session.get('gemini_key')
            openai_key = request.session.get('openai_key')
            embedding_id = request.POST.get('embedding_config_id')
            chunking_id = request.POST.get('chunking_config_id')
            embedding_config = None
            if embedding_id:
                try:
                    embedding_config = owned_embedding_configs(request).filter(pk=int(embedding_id)).first()
                except ValueError:
                    return JsonResponse({'error': 'Invalid embedding configuration'}, status=400)
                if not embedding_config:
                    return JsonResponse({'error': 'Embedding configuration not found'}, status=404)
            try:
                chunking_config = _selected_chunking_config(request, chunking_id)
            except ChunkingConfigurationError as exc:
                return JsonResponse({'error': str(exc)}, status=400)
            if not request.user.is_authenticated and not (gemini_key or openai_key or embedding_config):
                return redirect('index')

            form.instance.uses_configured_embeddings = embedding_config is not None
            pdf_doc = form.save()
            
            vector_store_root = os.path.join(getattr(settings, 'DATA_DIR', settings.BASE_DIR), 'vector_stores')
            if not os.path.exists(vector_store_root):
                os.makedirs(vector_store_root)
            
            folder_name = f"doc_{pdf_doc.id}"
            vector_store_path = os.path.join(vector_store_root, folder_name)
            
            pdf_doc.vector_store_path = vector_store_path
            pdf_doc.save()
            
            try:
                # Use server keys if admin, otherwise session keys
                g_key = None if request.user.is_authenticated else gemini_key
                o_key = None if request.user.is_authenticated else openai_key
                
                options = {'document_id': pdf_doc.id}
                if chunking_config:
                    options['chunking'] = _chunking_values(chunking_config)
                if embedding_config:
                    configuration = _embedding_values(embedding_config)
                    key = _embedding_key(embedding_config)
                    embeddings = get_embedding_provider(configuration, key)
                    options['embeddings'] = embeddings
                vectorstore = process_pdf(
                    pdf_doc.file.path, vector_store_path, gemini_key=g_key, openai_key=o_key, **options
                )
                if embedding_config:
                    if vectorstore.index.d != embeddings.dimension:
                        raise ValueError('FAISS index dimension does not match the embedding provider.')
                    write_embedding_metadata(vector_store_path, configuration, embeddings.dimension)
                    _save_embedding_dimension(embedding_config, configuration, embeddings.dimension)
                pdf_doc.status = 'COMPLETED'
                pdf_doc.save()
            except Exception as e:
                pdf_doc.status = 'FAILED'
                pdf_doc.save()
                if embedding_config or chunking_config:
                    logger.error("Error processing PDF with configured settings (%s)", type(e).__name__)
                    if isinstance(e, (CredentialConfigurationError, EmbeddingConfigurationError, ChunkingConfigurationError)):
                        messages.error(request, f'PDF processing failed: {e}')
                    else:
                        messages.error(request, 'PDF processing failed. Check the file, chunking settings and embedding credentials.')
                else:
                    logger.error(f"Error processing PDF: {str(e)}")
            
            return redirect('index')
    return redirect('index')

def ask_question(request):
    if request.method == 'POST':
        query = request.POST.get('query')
        doc_id = request.POST.get('doc_id')
        model_name = request.POST.get('model_name')
        config_id = request.POST.get('llm_config_id')
        embedding_id = request.POST.get('embedding_config_id')
        
        gemini_key = request.session.get('gemini_key')
        openai_key = request.session.get('openai_key')
        
        if not request.user.is_authenticated and not (gemini_key or openai_key or config_id):
            return JsonResponse({'error': 'Please provide an LLM API key first'}, status=401)

        if not query or not doc_id:
            return JsonResponse({'error': 'Missing query or document selection'}, status=400)
            
        try:
            pdf_doc = PDFDocument.objects.get(id=doc_id)
            if not pdf_doc.vector_store_path or not os.path.exists(pdf_doc.vector_store_path):
                return JsonResponse({'error': 'Vector store not found'}, status=404)
            
            g_key = None if request.user.is_authenticated else gemini_key
            o_key = None if request.user.is_authenticated else openai_key
            
            options = {}
            if pdf_doc.uses_configured_embeddings:
                if not embedding_id:
                    return JsonResponse({'error': 'Select the embedding configuration used to index this document'}, status=400)
                try:
                    embedding_config = owned_embedding_configs(request).filter(pk=int(embedding_id)).first()
                except ValueError:
                    return JsonResponse({'error': 'Invalid embedding configuration'}, status=400)
                if not embedding_config:
                    return JsonResponse({'error': 'Embedding configuration not found'}, status=404)
                configuration = _embedding_values(embedding_config)
                try:
                    key = _embedding_key(embedding_config)
                    embeddings = get_embedding_provider(configuration, key)
                    validate_embedding_index(pdf_doc.vector_store_path, configuration, embeddings.dimension)
                except (CredentialConfigurationError, EmbeddingCompatibilityError, EmbeddingConfigurationError) as exc:
                    return JsonResponse({'error': str(exc)}, status=400)
                options['embeddings'] = embeddings
            elif embedding_id:
                return JsonResponse({'error': 'This legacy index does not have embedding metadata'}, status=400)
            elif not request.user.is_authenticated and not (gemini_key or openai_key):
                return JsonResponse({'error': 'An embedding API key is required for this legacy index'}, status=401)
            if config_id:
                try:
                    config_id = int(config_id)
                except ValueError:
                    return JsonResponse({'error': 'Invalid LLM configuration'}, status=400)
                config = owned_llm_configs(request).filter(pk=config_id, is_active=True).first()
                if not config:
                    return JsonResponse({'error': 'LLM configuration not found'}, status=404)
                try:
                    key = decrypt_credential(config.encrypted_api_key)
                except CredentialConfigurationError as exc:
                    return JsonResponse({'error': str(exc)}, status=400)
                options['llm'] = get_llm(config.provider, config.model_name, key, {
                    'temperature': config.temperature,
                    'max_output_tokens': config.max_output_tokens,
                })
                model_name = config.model_name
            answer = get_answer(query, pdf_doc.vector_store_path, model_name=model_name, gemini_key=g_key, openai_key=o_key, **options)
            return JsonResponse({'answer': answer})
        except EmbeddingConfigurationError as e:
            return JsonResponse({'error': str(e)}, status=400)
        except Exception as e:
            if config_id or embedding_id:
                logger.error("Configured question failed (%s)", type(e).__name__)
                return JsonResponse({'error': 'Unable to answer using the selected configuration'}, status=500)
            return JsonResponse({'error': str(e)}, status=500)
            
    return JsonResponse({'error': 'Invalid method'}, status=405)

@require_POST
def delete_document(request, doc_id):
    # Only allow admin to delete? Or anyone? User asked for admin login to use personal keys.
    # For now, let's keep it accessible but maybe restrict to admin later if needed.
    try:
        pdf_doc = get_object_or_404(PDFDocument, id=doc_id)
        if pdf_doc.vector_store_path and os.path.exists(pdf_doc.vector_store_path):
            shutil.rmtree(pdf_doc.vector_store_path)
        if pdf_doc.file and os.path.exists(pdf_doc.file.path):
            os.remove(pdf_doc.file.path)
        pdf_doc.delete()
        return JsonResponse({'success': True})
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)


def _llm_form_and_config(request):
    form = LLMConfigurationForm(request.POST)
    if not form.is_valid():
        return form, None
    config_id = form.cleaned_data['config_id']
    if config_id:
        return form, get_object_or_404(owned_llm_configs(request), pk=config_id)
    return form, None


@require_POST
def save_llm_config(request):
    form, config = _llm_form_and_config(request)
    if not form.is_valid():
        return JsonResponse({'error': 'Invalid configuration', 'fields': form.errors}, status=400)
    data = form.cleaned_data
    key = data['api_key']
    if config and config.provider != data['provider'] and not key:
        return JsonResponse({'error': 'Provide an API key when changing providers'}, status=400)
    if not key and (not config or not config.encrypted_api_key):
        return JsonResponse({'error': 'API key is required'}, status=400)
    try:
        encrypted = encrypt_credential(key) if key else config.encrypted_api_key
    except CredentialConfigurationError as exc:
        return JsonResponse({'error': str(exc)}, status=400)
    if config is None:
        config = LLMProviderConfig(**owner_values(request))
    for field in ('provider', 'model_name', 'temperature', 'max_output_tokens', 'is_active'):
        setattr(config, field, data[field])
    config.encrypted_api_key = encrypted
    config.save()
    return JsonResponse({'success': True, 'id': config.pk})


@require_POST
def test_llm_config(request):
    form, config = _llm_form_and_config(request)
    if not form.is_valid():
        return JsonResponse({'error': 'Invalid configuration', 'fields': form.errors}, status=400)
    data = form.cleaned_data
    try:
        if config and config.provider != data['provider'] and not data['api_key']:
            return JsonResponse({'error': 'Provide an API key when changing providers'}, status=400)
        key = data['api_key'] or decrypt_credential(config.encrypted_api_key if config else '')
    except CredentialConfigurationError as exc:
        return JsonResponse({'error': str(exc)}, status=400)
    try:
        llm = get_llm(data['provider'], data['model_name'], key, data)
        llm.invoke('Reply with OK.')
    except Exception as exc:
        logger.warning("LLM connection test failed (%s)", type(exc).__name__)
        return JsonResponse({'error': 'Connection test failed. Check the provider, model and API key.'}, status=502)
    return JsonResponse({'success': True, 'message': 'Connection successful.'})


@require_POST
def clear_llm_credential(request, config_id):
    config = get_object_or_404(owned_llm_configs(request), pk=config_id)
    config.encrypted_api_key = ''
    config.is_active = False
    config.save(update_fields=['encrypted_api_key', 'is_active', 'updated_at'])
    return JsonResponse({'success': True})


def _embedding_values(config):
    return {
        'provider': config.provider,
        'model_name': config.model_name,
        'model_revision': config.model_revision,
        'device': config.device,
        'normalize_embeddings': config.normalize_embeddings,
        'dimensions': config.dimensions,
    }


def _embedding_key(config):
    return None if config.provider == 'local' else decrypt_credential(config.encrypted_api_key)


def _save_embedding_dimension(config, values, dimension):
    EmbeddingConfig.objects.filter(
        pk=config.pk, provider=values['provider'], model_name=values['model_name'],
        model_revision=values['model_revision'], normalize_embeddings=values['normalize_embeddings'],
    ).update(dimensions=dimension)


def _embedding_form_and_config(request):
    form = EmbeddingConfigurationForm(request.POST)
    if not form.is_valid():
        return form, None
    config_id = form.cleaned_data['config_id']
    if config_id:
        return form, get_object_or_404(owned_embedding_configs(request), pk=config_id)
    return form, None


def _embedding_form_key(data, config):
    if data['provider'] == 'local':
        return None
    if data['api_key']:
        return data['api_key']
    if not config or config.provider != data['provider']:
        raise CredentialConfigurationError('An API key is required for this embedding provider.')
    return decrypt_credential(config.encrypted_api_key)


@require_POST
def save_embedding_config(request):
    form, config = _embedding_form_and_config(request)
    if not form.is_valid():
        return JsonResponse({'error': 'Invalid configuration', 'fields': form.errors}, status=400)
    data = form.cleaned_data
    try:
        key = _embedding_form_key(data, config)
        encrypted = encrypt_credential(key) if data['api_key'] and key else (
            config.encrypted_api_key if key and config else ''
        )
    except CredentialConfigurationError as exc:
        return JsonResponse({'error': str(exc)}, status=400)
    if config is None:
        config = EmbeddingConfig(**owner_values(request))
    changed = any(
        getattr(config, field) != data[field]
        for field in ('provider', 'model_name', 'model_revision', 'normalize_embeddings')
    )
    for field in ('provider', 'model_name', 'model_revision', 'device', 'normalize_embeddings'):
        setattr(config, field, data[field])
    if changed:
        config.dimensions = None
    config.encrypted_api_key = encrypted
    config.save()
    return JsonResponse({'success': True, 'id': config.pk})


@require_POST
def test_embedding_config(request):
    form, config = _embedding_form_and_config(request)
    if not form.is_valid():
        return JsonResponse({'error': 'Invalid configuration', 'fields': form.errors}, status=400)
    data = form.cleaned_data
    try:
        key = _embedding_form_key(data, config)
    except CredentialConfigurationError as exc:
        return JsonResponse({'error': str(exc)}, status=400)
    try:
        embeddings = get_embedding_provider(data, key)
        embeddings.embed_query('Test embedding generation.')
        if config and not data['api_key'] and all(
            getattr(config, field) == data[field]
            for field in ('provider', 'model_name', 'model_revision', 'normalize_embeddings')
        ):
            _save_embedding_dimension(config, data, embeddings.dimension)
    except EmbeddingConfigurationError as exc:
        return JsonResponse({'error': str(exc)}, status=400)
    except Exception as exc:
        logger.warning('Embedding test failed (%s)', type(exc).__name__)
        return JsonResponse({'error': 'Embedding test failed. Check the model, device and credentials.'}, status=502)
    return JsonResponse({'success': True, 'dimension': embeddings.dimension})


@require_POST
def clear_embedding_credential(request, config_id):
    config = get_object_or_404(owned_embedding_configs(request), pk=config_id)
    config.encrypted_api_key = ''
    config.save(update_fields=['encrypted_api_key', 'updated_at'])
    return JsonResponse({'success': True})


def _chunking_values(config):
    return {
        'strategy': config.strategy,
        'chunk_size': config.chunk_size,
        'chunk_overlap': config.chunk_overlap,
        'tokenizer_name': config.tokenizer_name,
        'semantic_threshold': config.semantic_threshold,
        'sentence_group_size': config.sentence_group_size,
        'additional_parameters': config.additional_parameters,
    }


def _selected_chunking_config(request, config_id):
    if not config_id:
        return None
    try:
        config_id = int(config_id)
    except ValueError:
        raise ChunkingConfigurationError('Invalid chunking configuration.')
    return get_object_or_404(owned_chunking_configs(request), pk=config_id)


@require_POST
def save_chunking_config(request):
    form = ChunkingConfigurationForm(request.POST)
    if not form.is_valid():
        return JsonResponse({'error': 'Invalid chunking configuration', 'fields': form.errors}, status=400)
    data = form.cleaned_data
    config_id = data['config_id']
    config = get_object_or_404(owned_chunking_configs(request), pk=config_id) if config_id else ChunkingConfig(**owner_values(request))
    for field in ('strategy', 'chunk_size', 'chunk_overlap', 'tokenizer_name', 'semantic_threshold', 'sentence_group_size', 'additional_parameters'):
        setattr(config, field, data[field])
    config.save()
    return JsonResponse({'success': True, 'id': config.pk})


@require_POST
def preview_chunks(request):
    uploaded = request.FILES.get('file')
    if not uploaded or Path(uploaded.name).suffix.lower() != '.pdf':
        return JsonResponse({'error': 'Select a PDF file to preview.'}, status=400)
    try:
        selected = _selected_chunking_config(request, request.POST.get('chunking_config_id'))
        chunking = _chunking_values(selected) if selected else DEFAULT_CHUNKING.copy()
        embeddings = None
        if chunking['strategy'] == 'semantic':
            embedding_id = request.POST.get('embedding_config_id')
            if embedding_id:
                try:
                    config = get_object_or_404(owned_embedding_configs(request), pk=int(embedding_id))
                except ValueError:
                    return JsonResponse({'error': 'Invalid embedding configuration'}, status=400)
                embeddings = get_embedding_provider(_embedding_values(config), _embedding_key(config))
            else:
                gemini_key = None if request.user.is_authenticated else request.session.get('gemini_key')
                openai_key = None if request.user.is_authenticated else request.session.get('openai_key')
                if not request.user.is_authenticated and not (gemini_key or openai_key):
                    return JsonResponse({'error': 'Semantic preview requires an embedding configuration or API key.'}, status=401)
                embeddings = get_embeddings(gemini_key=gemini_key, openai_key=openai_key)
        with tempfile.NamedTemporaryFile(suffix='.pdf') as temporary:
            for block in uploaded.chunks():
                temporary.write(block)
            temporary.flush()
            documents = load_pdf(temporary.name, source=Path(uploaded.name).name)
            chunks = split_documents(documents, chunking['strategy'], chunking, embeddings=embeddings)
        sizes = [len(chunk.page_content) for chunk in chunks]
        return JsonResponse({
            'success': True,
            'total_chunks': len(chunks),
            'average_size': sum(sizes) / len(sizes) if sizes else 0,
            'max_size': max(sizes, default=0),
            'previews': [{'text': chunk.page_content[:500], 'metadata': chunk.metadata} for chunk in chunks[:5]],
        })
    except Http404:
        raise
    except (ChunkingConfigurationError, CredentialConfigurationError, EmbeddingConfigurationError) as exc:
        return JsonResponse({'error': str(exc)}, status=400)
    except Exception as exc:
        logger.warning('PDF preview failed (%s)', type(exc).__name__)
        return JsonResponse({'error': 'PDF preview failed. Check the file, chunking settings and embedding credentials.'}, status=400)
