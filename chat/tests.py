import os
import hashlib
import json
from datetime import timedelta
from io import StringIO
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
from cryptography.fernet import Fernet
from django.contrib.auth import get_user_model
from django.core.management import call_command
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import Client, SimpleTestCase, TestCase, override_settings
from django.urls import reverse
from django.utils import timezone
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from . import utils
from .models import ChunkingConfig, EmbeddingConfig, LLMProviderConfig, PDFDocument
from .services import chunking, embedding_factory, generation, ingestion, llm_factory, pipeline
from .services.configuration import decrypt_credential


class FakeEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [[float(len(text)), 1.0] for text in texts]

    def embed_query(self, text):
        return [float(len(text)), 1.0]


class EmbeddingSelectionTests(SimpleTestCase):
    @override_settings(GOOGLE_API_KEY='server-key')
    @patch('chat.services.embedding_factory.GoogleGenerativeAIEmbeddings')
    @patch('chat.services.embedding_factory.OpenAIEmbeddings')
    def test_key_precedence_and_server_fallback(self, openai, gemini):
        embedding_factory.get_embeddings(gemini_key='gemini', openai_key='openai')
        openai.assert_called_once_with(openai_api_key='openai')
        gemini.assert_not_called()

        embedding_factory.get_embeddings(gemini_key='gemini')
        gemini.assert_called_with(
            model='models/gemini-embedding-001', google_api_key='gemini'
        )
        embedding_factory.get_embeddings()
        gemini.assert_called_with(
            model='models/gemini-embedding-001', google_api_key='server-key'
        )


class PipelineTests(SimpleTestCase):
    @patch('chat.services.pipeline.generate_answer', return_value='answer')
    @patch('chat.services.pipeline.get_embeddings', return_value=FakeEmbeddings())
    @patch('chat.services.ingestion.get_embeddings', return_value=FakeEmbeddings())
    @patch('chat.services.ingestion.PyPDFLoader')
    def test_ingest_and_load_real_faiss_index(
        self, loader, ingestion_embeddings, query_embeddings, generate_answer
    ):
        loader.return_value.load.return_value = [
            Document(page_content='A document about Django.', metadata={'page': 0})
        ]
        with TemporaryDirectory() as directory:
            result = ingestion.process_pdf('document.pdf', directory, gemini_key='key')
            self.assertTrue(os.path.isfile(os.path.join(directory, 'index.faiss')))
            self.assertEqual(result.similarity_search('Django')[0].metadata['page'], 0)
            answer = pipeline.get_answer('question', directory, gemini_key='key')

        self.assertEqual(answer, 'answer')
        ingestion_embeddings.assert_called_once_with(gemini_key='key', openai_key=None)
        query_embeddings.assert_called_once_with(gemini_key='key', openai_key=None)
        args, kwargs = generate_answer.call_args
        self.assertEqual(args[0], 'question')
        self.assertEqual(args[2], 'models/gemini-1.5-flash')
        self.assertEqual(args[1].similarity_search('Django')[0].metadata['page'], 0)
        self.assertEqual(kwargs, {'gemini_key': 'key', 'openai_key': None})

    @patch('chat.services.pipeline.process_pdf', return_value='index')
    @patch('chat.services.pipeline.get_answer', return_value='answer')
    @patch('chat.services.embedding_factory.get_embeddings', return_value='embeddings')
    def test_legacy_wrappers_delegate(self, embeddings, answer, process):
        self.assertEqual(utils.get_embeddings('g', 'o'), 'embeddings')
        self.assertEqual(utils.process_pdf('file', 'path', 'g', 'o'), 'index')
        self.assertEqual(utils.get_answer('q', 'path', 'gpt-4o', 'g', 'o'), 'answer')
        embeddings.assert_called_once_with(gemini_key='g', openai_key='o')
        process.assert_called_once_with('file', 'path', gemini_key='g', openai_key='o')
        answer.assert_called_once_with(
            'q', 'path', model_name='gpt-4o', gemini_key='g', openai_key='o'
        )


class GenerationTests(SimpleTestCase):
    @override_settings(GOOGLE_API_KEY='server-key')
    @patch('chat.services.generation.create_retrieval_chain')
    @patch('chat.services.generation.create_stuff_documents_chain')
    @patch('chat.services.generation.ChatGoogleGenerativeAI')
    @patch('chat.services.generation.ChatOpenAI')
    def test_model_selection_and_gemini_fallback(
        self, openai, gemini, create_stuff, create_retrieval
    ):
        store = Mock()
        create_retrieval.return_value.invoke.return_value = {'answer': 'response'}
        self.assertEqual(
            generation.generate_answer('q', store, 'gpt-4o', openai_key='key'),
            'response',
        )
        openai.assert_called_once_with(model='gpt-4o', temperature=0.3, openai_api_key='key')
        create_retrieval.return_value.invoke.assert_called_with({'input': 'q'})

        generation.generate_answer('q', store, 'gpt-4o')
        gemini.assert_called_once_with(
            model='models/gemini-1.5-flash', temperature=0.3,
            google_api_key='server-key',
        )


class ExistingViewFlowTests(TestCase):
    def setUp(self):
        self.storage = TemporaryDirectory()
        self.addCleanup(self.storage.cleanup)
        settings = override_settings(
            DATA_DIR=self.storage.name,
            MEDIA_ROOT=os.path.join(self.storage.name, 'media'),
        )
        settings.enable()
        self.addCleanup(settings.disable)
        session = self.client.session
        session['gemini_key'] = 'session-gemini'
        session['openai_key'] = 'session-openai'
        session.save()

    def upload(self):
        return self.client.post(reverse('upload_pdf'), {
            'title': 'Example',
            'file': SimpleUploadedFile('example.pdf', b'fake pdf', content_type='application/pdf'),
        })

    @patch('chat.views.process_pdf')
    def test_upload_and_question_forward_session_keys(self, process_pdf):
        response = self.upload()
        self.assertRedirects(response, reverse('index'), fetch_redirect_response=False)
        document = PDFDocument.objects.get()
        self.assertEqual(document.status, 'COMPLETED')
        self.assertEqual(
            document.vector_store_path,
            os.path.join(self.storage.name, 'vector_stores', f'doc_{document.id}'),
        )
        process_pdf.assert_called_once_with(
            document.file.path, document.vector_store_path,
            gemini_key='session-gemini', openai_key='session-openai', document_id=document.id,
        )

        os.makedirs(document.vector_store_path)
        with patch('chat.views.get_answer', return_value='answer') as get_answer:
            response = self.client.post(reverse('ask_question'), {
                'query': 'question', 'doc_id': document.id, 'model_name': 'gpt-4o',
            })
        self.assertEqual(response.json(), {'answer': 'answer'})
        get_answer.assert_called_once_with(
            'question', document.vector_store_path, model_name='gpt-4o',
            gemini_key='session-gemini', openai_key='session-openai',
        )

    def test_delete_url_in_page_follows_the_url_prefix(self):
        html = self.client.get(reverse('index')).content.decode()
        self.assertIn(f"`{reverse('delete_document', args=[0])}`.replace('/0/'", html)
        self.assertNotIn('fetch(`/delete/', html)

    @patch('chat.views.process_pdf', side_effect=ValueError('bad PDF'))
    def test_failed_upload_preserves_failed_status(self, process_pdf):
        with self.assertLogs('chat.views', level='ERROR'):
            response = self.upload()
        self.assertRedirects(response, reverse('index'), fetch_redirect_response=False)
        self.assertEqual(PDFDocument.objects.get().status, 'FAILED')

    @patch('chat.views.process_pdf')
    def test_authenticated_upload_uses_server_credentials(self, process_pdf):
        user = get_user_model().objects.create_user(username='user')
        self.client.force_login(user)
        self.upload()
        document = PDFDocument.objects.get()
        process_pdf.assert_called_once_with(
            document.file.path, document.vector_store_path, gemini_key=None, openai_key=None,
            document_id=document.id,
        )

    @patch('chat.services.pipeline.generate_answer', return_value='answer')
    @patch('chat.services.pipeline.get_embeddings', return_value=FakeEmbeddings())
    @patch('chat.services.ingestion.get_embeddings', return_value=FakeEmbeddings())
    @patch('chat.services.ingestion.PyPDFLoader')
    def test_existing_routes_through_services(
        self, loader, ingestion_embeddings, query_embeddings, generate_answer
    ):
        loader.return_value.load.return_value = [
            Document(page_content='Example document.', metadata={'page': 0})
        ]
        self.upload()
        document = PDFDocument.objects.get()
        self.assertEqual(document.status, 'COMPLETED')
        self.assertTrue(os.path.isfile(os.path.join(document.vector_store_path, 'index.faiss')))

        response = self.client.post(reverse('ask_question'), {
            'query': 'question', 'doc_id': document.id, 'model_name': 'gpt-4o',
        })
        self.assertEqual(response.json(), {'answer': 'answer'})
        generate_answer.assert_called_once()
        args, kwargs = generate_answer.call_args
        self.assertEqual(args[2], 'gpt-4o')
        self.assertEqual(args[1].similarity_search('question')[0].metadata['page'], 0)
        self.assertEqual(kwargs, {
            'gemini_key': 'session-gemini', 'openai_key': 'session-openai',
        })

        response = self.client.post(reverse('delete_document', args=[document.id]))
        self.assertEqual(response.json(), {'success': True})
        self.assertFalse(os.path.exists(document.vector_store_path))
        self.assertFalse(os.path.exists(document.file.path))
        self.assertFalse(PDFDocument.objects.exists())


class LLMFactoryTests(SimpleTestCase):
    def test_provider_initialization(self):
        constructors = {
            'gemini': ('ChatGoogleGenerativeAI', 'google_api_key'),
            'openai': ('ChatOpenAI', 'openai_api_key'),
            'anthropic': ('ChatAnthropic', 'anthropic_api_key'),
            'groq': ('ChatGroq', 'groq_api_key'),
        }
        for provider, (constructor, key_parameter) in constructors.items():
            with self.subTest(provider=provider), patch(f'chat.services.llm_factory.{constructor}') as mock:
                result = llm_factory.get_llm(provider, 'model', 'key', {
                    'temperature': 0.4, 'max_output_tokens': 123,
                })
                self.assertIs(result, mock.return_value)
                mock.assert_called_once_with(
                    model='model', temperature=0.4, max_tokens=123, **{key_parameter: 'key'}
                )
        with self.assertRaises(ValueError):
            llm_factory.get_llm('unknown', 'model', 'key', {
                'temperature': 0.3, 'max_output_tokens': 100,
            })
        with self.assertRaises(ValueError):
            llm_factory.get_llm('openai', 'model', '', {
                'temperature': 0.3, 'max_output_tokens': 100,
            })
        with self.assertRaises(ValueError):
            llm_factory.get_llm('openai', 'model', 'key', {
                'temperature': 2, 'max_output_tokens': 100,
            })


@override_settings(RAG_CREDENTIAL_ENCRYPTION_KEY=Fernet.generate_key().decode())
class LLMConfigurationViewTests(TestCase):
    def setUp(self):
        self.payload = {
            'provider': 'anthropic', 'model_name': 'claude-test',
            'api_key': 'private-api-key', 'temperature': '0.4',
            'max_output_tokens': '128', 'is_active': 'on',
        }

    def save_config(self, client=None, **changes):
        data = {**self.payload, **changes}
        return (client or self.client).post(reverse('save_llm_config'), data)

    def test_encrypted_storage_owner_isolation_and_clear(self):
        response = self.save_config()
        self.assertEqual(response.status_code, 200)
        config = LLMProviderConfig.objects.get()
        self.assertNotIn('private-api-key', config.encrypted_api_key)
        self.assertEqual(decrypt_credential(config.encrypted_api_key), 'private-api-key')
        self.assertNotIn('private-api-key', str(response.content))
        with patch('chat.views.list_gemini_models', return_value=[]):
            page = self.client.get(reverse('index'))
        self.assertContains(page, 'claude-test')
        self.assertContains(page, 'llm-settings-form')
        self.assertContains(page, "llm-provider-registry")
        self.assertContains(page, "populateModels")
        self.assertNotContains(page, 'private-api-key')
        self.assertNotContains(page, config.encrypted_api_key)

        other = Client()
        edit = other.post(reverse('save_llm_config'), {**self.payload, 'config_id': config.pk})
        self.assertEqual(edit.status_code, 404)
        self.assertEqual(other.post(reverse('clear_llm_credential', args=[config.pk])).status_code, 404)
        with patch('chat.views.list_gemini_models', return_value=[]):
            page = other.get(reverse('index'))
        self.assertNotContains(page, 'claude-test')

        update = self.save_config(config_id=config.pk, api_key='', temperature='0.5')
        self.assertEqual(update.status_code, 200)
        config.refresh_from_db()
        self.assertEqual(config.temperature, 0.5)
        self.assertEqual(decrypt_credential(config.encrypted_api_key), 'private-api-key')
        changed_provider = self.save_config(config_id=config.pk, provider='openai', api_key='')
        self.assertEqual(changed_provider.status_code, 400)
        clear = self.client.post(reverse('clear_llm_credential', args=[config.pk]))
        self.assertEqual(clear.status_code, 200)
        config.refresh_from_db()
        self.assertEqual(config.encrypted_api_key, '')
        self.assertFalse(config.is_active)

    @override_settings(RAG_CREDENTIAL_ENCRYPTION_KEY=None)
    def test_missing_encryption_key_fails_without_saving(self):
        response = self.save_config()
        self.assertEqual(response.status_code, 400)
        self.assertIn('encryption', response.json()['error'].lower())
        self.assertFalse(LLMProviderConfig.objects.exists())

    @patch('chat.views.get_llm')
    def test_connection_and_errors_do_not_expose_keys(self, get_llm):
        get_llm.return_value.invoke.return_value = 'OK'
        response = self.client.post(reverse('test_llm_config'), self.payload)
        self.assertEqual(response.json()['message'], 'Connection successful.')
        get_llm.return_value.invoke.assert_called_once_with('Reply with OK.')
        get_llm.return_value.invoke.side_effect = RuntimeError('private-api-key')
        with self.assertLogs('chat.views', level='WARNING') as logs:
            response = self.client.post(reverse('test_llm_config'), self.payload)
        self.assertEqual(response.status_code, 502)
        self.assertNotIn('private-api-key', str(response.content))
        self.assertNotIn('private-api-key', str(logs.output))

    def test_login_transfers_anonymous_configs_and_logout_preserves_account(self):
        self.save_config()
        config = LLMProviderConfig.objects.get()
        user = get_user_model().objects.create_user(username='owner', password='password')
        response = self.client.post(reverse('login'), {'username': 'owner', 'password': 'password'})
        self.assertRedirects(response, reverse('index'), fetch_redirect_response=False)
        config.refresh_from_db()
        self.assertEqual(config.user, user)
        self.assertEqual(config.session_owner_hash, '')
        self.assertIsNone(config.session_expires_at)
        self.client.get(reverse('logout'))
        self.assertTrue(LLMProviderConfig.objects.filter(pk=config.pk).exists())
        other = Client()
        self.assertEqual(other.post(reverse('clear_llm_credential', args=[config.pk])).status_code, 404)
        self.client.force_login(user)
        self.assertEqual(self.client.post(reverse('clear_llm_credential', args=[config.pk])).status_code, 200)

    def test_anonymous_clear_logout_and_expiry_cleanup(self):
        self.save_config()
        self.client.post(reverse('clear_keys'))
        self.assertFalse(LLMProviderConfig.objects.exists())
        self.save_config()
        self.client.get(reverse('logout'))
        self.assertFalse(LLMProviderConfig.objects.exists())
        self.save_config()
        config = LLMProviderConfig.objects.get()
        config.session_expires_at = timezone.now() - timedelta(seconds=1)
        config.save(update_fields=['session_expires_at'])
        self.assertEqual(self.client.post(reverse('clear_llm_credential', args=[config.pk])).status_code, 404)
        call_command('cleanup_rag_sessions', stdout=StringIO())
        self.assertFalse(LLMProviderConfig.objects.exists())

    @patch('chat.views.get_llm')
    def test_saved_config_is_used_for_chat_with_legacy_embedding_keys(self, get_llm):
        self.save_config()
        config = LLMProviderConfig.objects.get()
        session = self.client.session
        session['gemini_key'] = 'embedding-key'
        session.save()
        with TemporaryDirectory() as directory:
            document = PDFDocument.objects.create(
                title='Example', file='pdfs/example.pdf', vector_store_path=directory, status='COMPLETED'
            )
            with patch('chat.views.get_answer', return_value='answer') as answer:
                response = self.client.post(reverse('ask_question'), {
                    'doc_id': document.pk, 'query': 'question', 'model_name': 'legacy',
                    'llm_config_id': config.pk,
                })
        self.assertEqual(response.json(), {'answer': 'answer'})
        get_llm.assert_called_once_with('anthropic', 'claude-test', 'private-api-key', {
            'temperature': 0.4, 'max_output_tokens': 128,
        })
        self.assertEqual(answer.call_args.kwargs['gemini_key'], 'embedding-key')
        self.assertIs(answer.call_args.kwargs['llm'], get_llm.return_value)
        self.assertEqual(answer.call_args.kwargs['model_name'], 'claude-test')

    @patch('chat.views.get_llm')
    def test_chat_cannot_use_another_sessions_config(self, get_llm):
        self.save_config()
        config = LLMProviderConfig.objects.get()
        other = Client()
        session = other.session
        session['gemini_key'] = 'embedding-key'
        session.save()
        with TemporaryDirectory() as directory:
            document = PDFDocument.objects.create(
                title='Shared', file='pdfs/shared.pdf', vector_store_path=directory, status='COMPLETED'
            )
            response = other.post(reverse('ask_question'), {
                'doc_id': document.pk, 'query': 'question', 'model_name': 'legacy',
                'llm_config_id': config.pk,
            })
        self.assertEqual(response.status_code, 404)
        get_llm.assert_not_called()


class EmbeddingFactoryTests(SimpleTestCase):
    def test_local_batch_query_instructions_and_normalization(self):
        model = Mock()
        model.get_embedding_dimension.return_value = 2
        model.encode.side_effect = lambda texts, **kwargs: np.array([[3.0, 4.0] for _ in texts])
        config = {
            'provider': 'local', 'model_name': 'BAAI/bge-small-en-v1.5',
            'model_revision': 'revision', 'device': 'cpu', 'normalize_embeddings': True,
        }
        with patch('chat.services.embedding_factory._load_local_model', return_value=model) as load:
            embeddings = embedding_factory.get_embedding_provider(config)
            self.assertEqual(embeddings.dimension, 2)
            self.assertEqual(embeddings.embed_documents(['one', 'two']), [[0.6, 0.8], [0.6, 0.8]])
            self.assertEqual(embeddings.embed_query('question'), [0.6, 0.8])
        load.assert_called_once_with('BAAI/bge-small-en-v1.5', 'revision', 'cpu')
        self.assertEqual(model.encode.call_args_list[0].args[0], ['one', 'two'])
        self.assertEqual(
            model.encode.call_args_list[1].args[0],
            ['Represent this sentence for searching relevant passages: question'],
        )
        self.assertEqual(model.encode.call_args_list[0].kwargs['batch_size'], 32)

        model.reset_mock()
        with patch('chat.services.embedding_factory._load_local_model', return_value=model):
            embeddings = embedding_factory.get_embedding_provider({**config, 'model_name': 'BAAI/bge-m3'})
            embeddings.embed_query('question')
        self.assertEqual(model.encode.call_args.args[0], ['question'])

    def test_cached_model_is_keyed_by_revision_and_device(self):
        embedding_factory._load_local_model.cache_clear()
        self.addCleanup(embedding_factory._load_local_model.cache_clear)
        with patch('sentence_transformers.SentenceTransformer') as constructor:
            first = embedding_factory._load_local_model('model', 'v1', 'cpu')
            self.assertIs(first, embedding_factory._load_local_model('model', 'v1', 'cpu'))
            embedding_factory._load_local_model('model', 'v2', 'cpu')
        self.assertEqual(constructor.call_count, 2)
        constructor.assert_any_call('model', revision='v1', device='cpu')
        constructor.assert_any_call('model', revision='v2', device='cpu')

    @patch('chat.services.embedding_factory.OpenAIEmbeddings')
    def test_hosted_dimensions_are_measured_and_vectors_checked(self, constructor):
        provider = constructor.return_value
        provider.embed_query.return_value = [1.0, 2.0, 3.0]
        provider.embed_documents.return_value = [[1.0, 2.0, 3.0]]
        config = {
            'provider': 'openai', 'model_name': 'custom', 'model_revision': '',
            'device': 'cpu', 'normalize_embeddings': False,
        }
        embeddings = embedding_factory.get_embedding_provider(config, 'key')
        self.assertEqual(embeddings.dimension, 3)
        constructor.assert_called_once_with(model='custom', openai_api_key='key')
        self.assertEqual(embeddings.embed_documents(['one']), [[1.0, 2.0, 3.0]])
        provider.embed_query.return_value = [1.0]
        with self.assertRaises(embedding_factory.EmbeddingConfigurationError):
            embeddings.embed_query('query')
        provider.embed_query.return_value = [1.0, 2.0, 3.0]
        with self.assertRaises(embedding_factory.EmbeddingConfigurationError):
            embedding_factory.get_embedding_provider({**config, 'dimensions': 2}, 'key')
        provider.embed_documents.return_value = [[float('nan'), 2.0, 3.0]]
        with self.assertRaises(embedding_factory.EmbeddingConfigurationError):
            embeddings.embed_documents(['one'])

    @patch('chat.services.embedding_factory.GoogleGenerativeAIEmbeddings')
    def test_gemini_embeddings_use_configured_model_and_key(self, constructor):
        constructor.return_value.embed_query.return_value = [1.0, 2.0]
        config = {
            'provider': 'gemini', 'model_name': 'models/example', 'model_revision': '',
            'device': 'cpu', 'normalize_embeddings': False,
        }
        embeddings = embedding_factory.get_embedding_provider(config, 'key')
        self.assertEqual(embeddings.dimension, 2)
        constructor.assert_called_once_with(model='models/example', google_api_key='key')


@override_settings(RAG_CREDENTIAL_ENCRYPTION_KEY=Fernet.generate_key().decode())
class EmbeddingConfigurationViewTests(TestCase):
    def setUp(self):
        self.payload = {
            'provider': 'local', 'model_name': 'sentence-transformers/all-MiniLM-L6-v2',
            'model_revision': 'revision', 'device': 'cpu', 'normalize_embeddings': 'on',
            'api_key': '',
        }

    def save_config(self, client=None, **changes):
        return (client or self.client).post(reverse('save_embedding_config'), {**self.payload, **changes})

    @override_settings(RAG_CREDENTIAL_ENCRYPTION_KEY=None)
    def test_local_config_requires_no_api_or_encryption_key(self):
        response = self.save_config()
        self.assertEqual(response.status_code, 200)
        config = EmbeddingConfig.objects.get()
        self.assertEqual(config.encrypted_api_key, '')
        with patch('chat.views.list_gemini_models', return_value=[]):
            page = self.client.get(reverse('index'))
        self.assertContains(page, 'all-MiniLM-L6-v2')
        self.assertContains(page, 'upload-embedding-selector')
        self.assertContains(page, 'embedding-provider-registry')

    def test_hosted_credentials_encrypted_and_scoped(self):
        response = self.save_config(
            provider='openai', model_name='text-embedding-3-small',
            model_revision='', api_key='embedding-secret',
        )
        self.assertEqual(response.status_code, 200)
        config = EmbeddingConfig.objects.get()
        self.assertNotIn('embedding-secret', config.encrypted_api_key)
        self.assertEqual(decrypt_credential(config.encrypted_api_key), 'embedding-secret')
        other = Client()
        self.assertEqual(other.post(
            reverse('clear_embedding_credential', args=[config.pk])
        ).status_code, 404)
        self.assertEqual(self.client.post(
            reverse('clear_embedding_credential', args=[config.pk])
        ).status_code, 200)
        config.refresh_from_db()
        self.assertEqual(config.encrypted_api_key, '')

    def test_other_session_cannot_use_embedding_configuration(self):
        self.save_config()
        config = EmbeddingConfig.objects.get()
        other = Client()
        session = other.session
        session['gemini_key'] = 'another-key'
        session.save()
        with TemporaryDirectory() as directory:
            document = PDFDocument.objects.create(
                title='Shared', file='pdfs/shared.pdf', vector_store_path=directory,
                status='COMPLETED', uses_configured_embeddings=True,
            )
            response = other.post(reverse('ask_question'), {
                'doc_id': document.pk, 'query': 'question', 'model_name': 'model',
                'embedding_config_id': config.pk,
            })
        self.assertEqual(response.status_code, 404)

    @patch('chat.views.get_embedding_provider')
    def test_test_embedding_measures_dimension_and_updates_matching_config(self, get_provider):
        self.save_config()
        config = EmbeddingConfig.objects.get()
        get_provider.return_value.dimension = 384
        response = self.client.post(reverse('test_embedding_config'), {**self.payload, 'config_id': config.pk})
        self.assertEqual(response.json(), {'success': True, 'dimension': 384})
        config.refresh_from_db()
        self.assertEqual(config.dimensions, 384)
        response = self.save_config(config_id=config.pk, model_name='BAAI/bge-m3')
        self.assertEqual(response.status_code, 200)
        config.refresh_from_db()
        self.assertIsNone(config.dimensions)

    @patch('chat.views.get_llm')
    @patch('chat.services.pipeline.generate_answer', return_value='answer')
    @patch('chat.services.ingestion.PyPDFLoader')
    @patch('chat.views.get_embedding_provider')
    def test_local_upload_query_and_mismatch_without_embedding_api_key(
        self, get_provider, loader, generate, get_llm
    ):
        self.save_config()
        config = EmbeddingConfig.objects.get()
        self.client.post(reverse('save_llm_config'), {
            'provider': 'groq', 'model_name': 'model', 'api_key': 'llm-key',
            'temperature': '0.3', 'max_output_tokens': '100', 'is_active': 'on',
        })
        llm = LLMProviderConfig.objects.get()
        get_provider.return_value = embedding_factory.CheckedEmbeddings(FakeEmbeddings(), 2, True)
        loader.return_value.load.return_value = [Document(page_content='Example.', metadata={'page': 0})]
        with TemporaryDirectory() as directory:
            with override_settings(DATA_DIR=directory, MEDIA_ROOT=os.path.join(directory, 'media')):
                response = self.client.post(reverse('upload_pdf'), {
                    'title': 'Example', 'file': SimpleUploadedFile('example.pdf', b'fake pdf'),
                    'embedding_config_id': config.pk,
                })
                self.assertEqual(response.status_code, 302)
                document = PDFDocument.objects.get()
                self.assertEqual(document.status, 'COMPLETED')
                self.assertTrue(document.uses_configured_embeddings)
                self.assertTrue(os.path.isfile(os.path.join(document.vector_store_path, 'embedding.json')))
                config.refresh_from_db()
                self.assertEqual(config.dimensions, 2)
                data = {
                    'query': 'question', 'doc_id': document.pk, 'model_name': 'legacy',
                    'llm_config_id': llm.pk, 'embedding_config_id': config.pk,
                }
                response = self.client.post(reverse('ask_question'), data)
                self.assertEqual(response.json(), {'answer': 'answer'})
                self.assertIs(generate.call_args.kwargs['llm'], get_llm.return_value)
                response = self.client.post(reverse('ask_question'), {**data, 'embedding_config_id': ''})
                self.assertEqual(response.status_code, 400)
                config.normalize_embeddings = False
                config.save(update_fields=['normalize_embeddings'])
                response = self.client.post(reverse('ask_question'), data)
                self.assertEqual(response.status_code, 400)
                self.assertIn('do not match', response.json()['error'])
                config.normalize_embeddings = True
                config.save(update_fields=['normalize_embeddings'])
                os.remove(os.path.join(document.vector_store_path, 'embedding.json'))
                response = self.client.post(reverse('ask_question'), data)
                self.assertEqual(response.status_code, 400)
                self.assertIn('metadata', response.json()['error'])

    def test_session_transfer_and_expiry_cleanup_include_embeddings(self):
        self.save_config()
        config = EmbeddingConfig.objects.get()
        user = get_user_model().objects.create_user(username='owner', password='password')
        self.client.post(reverse('login'), {'username': 'owner', 'password': 'password'})
        config.refresh_from_db()
        self.assertEqual(config.user, user)
        self.client.get(reverse('logout'))
        self.assertTrue(EmbeddingConfig.objects.filter(pk=config.pk).exists())
        self.save_config()
        anonymous = EmbeddingConfig.objects.get(user__isnull=True)
        anonymous.session_expires_at = timezone.now() - timedelta(seconds=1)
        anonymous.save(update_fields=['session_expires_at'])
        call_command('cleanup_rag_sessions', stdout=StringIO())
        self.assertFalse(EmbeddingConfig.objects.filter(pk=anonymous.pk).exists())
        self.assertTrue(EmbeddingConfig.objects.filter(pk=config.pk).exists())


class ChunkingServiceTests(SimpleTestCase):
    def setUp(self):
        self.document = Document(
            page_content='Alpha one. Alpha two. Banana three.',
            metadata={'document_id': 7, 'source': 'document.pdf', 'page': 2},
        )

    def config(self, strategy, **values):
        return {**chunking.DEFAULT_CHUNKING, 'strategy': strategy, **values}

    def assert_metadata(self, chunks, strategy):
        for index, chunk in enumerate(chunks):
            self.assertEqual(chunk.metadata['document_id'], 7)
            self.assertEqual(chunk.metadata['source'], 'document.pdf')
            self.assertEqual(chunk.metadata['page'], 2)
            self.assertEqual(chunk.metadata['chunk_index'], index)
            self.assertEqual(chunk.metadata['chunking_strategy'], strategy)
            self.assertEqual(
                chunk.metadata['content_hash'],
                hashlib.sha256(chunk.page_content.encode()).hexdigest(),
            )
            self.assertIn('section', chunk.metadata)

    def test_recursive_and_character_chunking_preserve_metadata(self):
        for strategy, params in (
            ('recursive', {'separators': [' ', '']}),
            ('character', {'separator': ' '}),
        ):
            with self.subTest(strategy=strategy):
                config = self.config(strategy, chunk_size=12, chunk_overlap=2, additional_parameters=params)
                chunks = chunking.split_documents([self.document], strategy, config)
                self.assertGreater(len(chunks), 1)
                self.assertTrue(all(len(item.page_content) <= 12 for item in chunks))
                self.assert_metadata(chunks, strategy)
                self.assertTrue(all(item.metadata['start_index'] >= 0 for item in chunks))

    def test_huggingface_token_splitter_respects_token_limit(self):
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast

        base = Tokenizer(models.WordLevel(
            {'[UNK]': 0, 'Alpha': 1, 'one': 2, 'two': 3, 'Banana': 4, 'three': 5, '.': 6},
            unk_token='[UNK]',
        ))
        base.pre_tokenizer = pre_tokenizers.Whitespace()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=base, unk_token='[UNK]')
        config = self.config('token', chunk_size=3, chunk_overlap=1, tokenizer_name='test-tokenizer')
        with patch('chat.services.chunking._tokenizer', return_value=tokenizer):
            chunks = chunking.split_documents([self.document], 'token', config)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(tokenizer.tokenize(item.page_content)) <= 3 for item in chunks))
        self.assert_metadata(chunks, 'token')

    @patch('chat.services.chunking._sentence_spans', return_value=[(0, 10), (11, 21), (22, 35)])
    def test_sentence_group_overlap(self, spans):
        config = self.config('sentence', sentence_group_size=2, chunk_overlap=1)
        chunks = chunking.split_documents([self.document], 'sentence', config)
        self.assertEqual([item.page_content for item in chunks], [
            'Alpha one. Alpha two.', 'Alpha two. Banana three.',
        ])
        self.assert_metadata(chunks, 'sentence')
        self.assertEqual([item.metadata['start_index'] for item in chunks], [0, 11])

    @patch('chat.services.chunking._sentence_spans', return_value=[(0, 10), (11, 21), (22, 35)])
    def test_semantic_boundaries_and_embedding_scope(self, spans):
        embeddings = Mock()
        embeddings.embed_documents.return_value = [[1, 0], [1, 0.1], [0, 1]]
        config = self.config('semantic', chunk_size=100, chunk_overlap=0, semantic_threshold=0.5)
        chunks = chunking.split_documents([self.document], 'semantic', config, embeddings)
        self.assertEqual([item.page_content for item in chunks], [
            'Alpha one. Alpha two.', 'Banana three.',
        ])
        embeddings.embed_documents.assert_called_once_with(['Alpha one.', 'Alpha two.', 'Banana three.'])
        self.assert_metadata(chunks, 'semantic')

    @patch('chat.services.chunking._sentence_spans', return_value=[(0, 25)])
    def test_semantic_splits_long_sentences_and_rejects_zero_vectors(self, spans):
        document = Document(page_content='a' * 25, metadata=self.document.metadata)
        embeddings = Mock()
        embeddings.embed_documents.return_value = [[1, 0]]
        config = self.config('semantic', chunk_size=10, chunk_overlap=0)
        chunks = chunking.split_documents([document], 'semantic', config, embeddings)
        self.assertEqual([len(item.page_content) for item in chunks], [10, 10, 5])
        embeddings.embed_documents.return_value = [[0, 0]]
        with self.assertRaises(chunking.ChunkingConfigurationError):
            chunking.split_documents([document], 'semantic', config, embeddings)

    def test_markdown_preserves_headers_and_rejects_pdf(self):
        config = self.config('markdown', chunk_overlap=0)
        document = Document(
            page_content='# Parent\n\nIntro\n\n## Child\n\nDetails\n\n###### Deep\n\nMore details',
            metadata={'source': 'notes.md', 'document_id': 7, 'page': None},
        )
        chunks = chunking.split_documents([document], 'markdown', config)
        self.assertTrue(any(item.metadata['section'] == 'Parent / Child' for item in chunks))
        self.assertTrue(any(item.metadata['section'] == 'Parent / Child / Deep' for item in chunks))
        self.assertTrue(all(item.metadata['chunking_strategy'] == 'markdown' for item in chunks))
        with self.assertRaises(chunking.ChunkingConfigurationError):
            chunking.split_documents([self.document], 'markdown', config)


class ChunkingViewTests(TestCase):
    def setUp(self):
        self.payload = {
            'strategy': 'sentence', 'chunk_size': '1000', 'chunk_overlap': '1',
            'tokenizer_name': '', 'semantic_threshold': '0.5', 'sentence_group_size': '2',
            'additional_parameters': '{}',
        }

    def save_config(self, **changes):
        return self.client.post(reverse('save_chunking_config'), {**self.payload, **changes})

    def test_validation_scoping_and_session_transfer(self):
        invalid = self.save_config(chunk_overlap='2')
        self.assertEqual(invalid.status_code, 400)
        self.assertFalse(ChunkingConfig.objects.exists())
        self.assertEqual(self.save_config().status_code, 200)
        config = ChunkingConfig.objects.get()
        other = Client()
        response = other.post(reverse('save_chunking_config'), {**self.payload, 'config_id': config.pk})
        self.assertEqual(response.status_code, 404)
        user = get_user_model().objects.create_user(username='owner', password='password')
        self.client.post(reverse('login'), {'username': 'owner', 'password': 'password'})
        config.refresh_from_db()
        self.assertEqual(config.user, user)
        self.client.get(reverse('logout'))
        self.assertTrue(ChunkingConfig.objects.filter(pk=config.pk).exists())

    @patch('chat.views.get_embedding_provider')
    @patch('chat.views.get_embeddings')
    @patch('chat.views.load_pdf')
    @patch('chat.services.chunking._sentence_spans', return_value=[(0, 4), (5, 9), (10, 16)])
    def test_preview_has_exact_stats_and_no_nonsemantic_embeddings(self, spans, load_pdf, get_embeddings, get_provider):
        self.save_config()
        config = ChunkingConfig.objects.get()
        load_pdf.return_value = [Document(
            page_content='One. Two. Three.', metadata={'source': 'example.pdf', 'page': 0, 'document_id': None},
        )]
        response = self.client.post(reverse('preview_chunks'), {
            'file': SimpleUploadedFile('example.pdf', b'fake pdf'), 'chunking_config_id': config.pk,
        })
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result['total_chunks'], 2)
        self.assertEqual(result['average_size'], 10.0)
        self.assertEqual(result['max_size'], 11)
        self.assertEqual(result['previews'][0]['text'], 'One. Two.')
        self.assertEqual(result['previews'][0]['metadata']['chunking_strategy'], 'sentence')
        self.assertFalse(os.path.exists(load_pdf.call_args.args[0]))
        get_embeddings.assert_not_called()
        get_provider.assert_not_called()
        self.assertFalse(PDFDocument.objects.exists())

    @patch('chat.views.get_embedding_provider')
    @patch('chat.views.load_pdf')
    @patch('chat.services.chunking._sentence_spans', return_value=[(0, 4), (5, 9), (10, 16)])
    def test_semantic_preview_embeds_sentences_but_not_final_chunks(self, spans, load_pdf, provider):
        self.save_config(strategy='semantic', chunk_overlap='0')
        config = ChunkingConfig.objects.get()
        self.client.post(reverse('save_embedding_config'), {
            'provider': 'local', 'model_name': 'test', 'model_revision': '',
            'device': 'cpu',
        })
        embedding = EmbeddingConfig.objects.get()
        load_pdf.return_value = [Document(page_content='One. Two. Three.', metadata={'source': 'example.pdf', 'page': 0})]
        provider.return_value.embed_documents.return_value = [[1, 0], [1, 0], [0, 1]]
        response = self.client.post(reverse('preview_chunks'), {
            'file': SimpleUploadedFile('example.pdf', b'fake pdf'),
            'chunking_config_id': config.pk, 'embedding_config_id': embedding.pk,
        })
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()['total_chunks'], 2)
        provider.return_value.embed_documents.assert_called_once_with(['One.', 'Two.', 'Three.'])
        provider.return_value.embed_query.assert_not_called()

    @patch('chat.services.ingestion.PyPDFLoader')
    @patch('chat.services.ingestion.get_embeddings', return_value=FakeEmbeddings())
    def test_selected_chunking_and_metadata_persist_in_faiss(self, get_embeddings, loader):
        from langchain_community.vectorstores import FAISS

        self.save_config(strategy='character', chunk_size='10', chunk_overlap='0',
                         additional_parameters='{"separator":" "}')
        config = ChunkingConfig.objects.get()
        session = self.client.session
        session['gemini_key'] = 'key'
        session.save()
        loader.return_value.load.return_value = [
            Document(page_content='alpha beta gamma', metadata={'source': 'example.pdf', 'page': 0})
        ]
        with TemporaryDirectory() as directory:
            with override_settings(DATA_DIR=directory, MEDIA_ROOT=os.path.join(directory, 'media')):
                response = self.client.post(reverse('upload_pdf'), {
                    'title': 'Example', 'file': SimpleUploadedFile('example.pdf', b'fake pdf'),
                    'chunking_config_id': config.pk,
                })
                self.assertEqual(response.status_code, 302)
                document = PDFDocument.objects.get()
                self.assertEqual(document.status, 'COMPLETED')
                with open(os.path.join(document.vector_store_path, 'chunking.json'), encoding='utf-8') as file:
                    self.assertEqual(json.load(file), {
                        'strategy': 'character', 'chunk_size': 10, 'chunk_overlap': 0, 'separator': ' ',
                    })
                index = FAISS.load_local(document.vector_store_path, FakeEmbeddings(), allow_dangerous_deserialization=True)
                chunks = index.similarity_search('alpha', k=2)
                self.assertTrue(all(item.metadata['document_id'] == document.pk for item in chunks))
                self.assertTrue(all(item.metadata['chunking_strategy'] == 'character' for item in chunks))
