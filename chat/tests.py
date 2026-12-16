import os
import hashlib

from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np

from django.test import SimpleTestCase, override_settings

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from . import utils

from .services import chunking, embedding_factory, generation, ingestion, llm_factory, pipeline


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
