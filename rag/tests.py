import json
import tempfile
from unittest import mock

from django.test import TestCase, override_settings
from django.urls import reverse

from rag.models import QueryLog
from rag.pipeline import datasets, metrics
from rag.pipeline.chunking import chunk_document, make_splitter
from rag.pipeline.judge import parse_judgement
from rag.pipeline.timing import StageTimer


class RetrievalMetricTests(TestCase):
    def test_single_gold_passage_at_rank_two(self):
        result = metrics.gold_retrieval_metrics(['a', 'gold', 'b', 'c', 'd'], {'gold'}, 5)
        self.assertAlmostEqual(result['precision_at_k'], 0.2)
        self.assertEqual(result['recall_at_k'], 1.0)
        self.assertEqual(result['hit_at_k'], 1.0)
        self.assertAlmostEqual(result['mrr'], 0.5)
        self.assertAlmostEqual(result['context_precision'], 0.5)
        self.assertAlmostEqual(result['ndcg_at_k'], 1 / __import__('math').log2(3))

    def test_miss_scores_zero(self):
        result = metrics.gold_retrieval_metrics(['a', 'b', 'c'], {'gold'}, 3)
        self.assertEqual((result['precision_at_k'], result['recall_at_k'], result['mrr']), (0.0, 0.0, 0.0))

    def test_gold_passage_split_into_two_chunks_counts_once_for_recall(self):
        result = metrics.gold_retrieval_metrics(['gold', 'gold', 'x'], {'gold'}, 3)
        self.assertEqual(result['recall_at_k'], 1.0)
        self.assertAlmostEqual(result['precision_at_k'], 2 / 3)

    def test_split_gold_passage_never_pushes_rank_metrics_above_one(self):
        result = metrics.gold_retrieval_metrics(['gold', 'gold', 'x'], {'gold'}, 5)
        self.assertEqual((result['context_precision'], result['ndcg_at_k'], result['recall_at_k']), (1.0, 1.0, 1.0))
        # Two gold passages: the repeat of g1 at rank 2 earns nothing, g2 at rank 3 is the second hit.
        result = metrics.gold_retrieval_metrics(['g1', 'g1', 'g2'], {'g1', 'g2'}, 3)
        self.assertAlmostEqual(result['context_precision'], (1 + 2 / 3) / 2)
        self.assertEqual(result['recall_at_k'], 1.0)
        self.assertEqual(result['precision_at_k'], 1.0)

    def test_pooled_recall_from_judge_labels(self):
        relevance = [True, False, True]  # top-3 of a pool that holds 4 relevant chunks
        result = metrics.retrieval_metrics(relevance, 4, 3)
        self.assertAlmostEqual(result['recall_at_k'], 0.5)
        self.assertAlmostEqual(result['context_precision'], (1 + 2 / 3) / 3)

    def test_precision_uses_retrieved_count_when_scope_is_small(self):
        self.assertEqual(metrics.precision_at_k([True], 5), 1.0)
        self.assertEqual(metrics.precision_at_k([], 5), 0.0)

    def test_recall_is_undefined_without_relevant_items(self):
        self.assertIsNone(metrics.recall_at_k([False, False], 0, 2))

    def test_percentiles(self):
        values = list(range(1, 101))
        summary = metrics.latency_summary(values)
        self.assertAlmostEqual(summary['p50'], 50.5)
        self.assertAlmostEqual(summary['p95'], 95.05)
        self.assertIsNone(metrics.latency_summary([None]))


class AnswerMetricTests(TestCase):
    def test_squad_normalisation_and_citations(self):
        self.assertEqual(metrics.exact_match('The Denver Broncos [1]', ['Denver Broncos']), 1.0)
        self.assertEqual(metrics.answer_contains('It was the Denver Broncos. [2]', ['Denver Broncos']), 1.0)
        self.assertAlmostEqual(metrics.f1_score('Denver won', ['Denver Broncos']), 0.5)
        self.assertEqual(metrics.f1_score('', ['x']), 0.0)
        self.assertEqual(metrics.exact_match('Super\u202fBowl\u202f50【1】', ['Super Bowl 50']), 1.0)
        self.assertEqual(metrics.exact_match('Miller\u2011Rabin. [1]', ['Miller-Rabin']), 1.0)
        self.assertEqual(metrics.exact_match('**Paris**', ['Paris']), 1.0)
        self.assertEqual(metrics.exact_match('Levi’s Stadium【1†L1-L3】', ["Levi's Stadium"]), 1.0)

    def test_clean_answer_normalises_citations(self):
        from rag.pipeline.generation import clean_answer
        self.assertEqual(clean_answer(' Paris【1†L1-L3】【2】 '), 'Paris[1][2]')


class JudgeParsingTests(TestCase):
    def test_json_and_fallbacks(self):
        self.assertEqual(parse_judgement('{"relevant": [1, 3]}', 3), [True, False, True])
        self.assertEqual(parse_judgement('{"relevant": ["2", 9, "x"]}', 3), [False, True, False])
        self.assertEqual(parse_judgement('passages 2 and 3', 3), [False, True, True])
        self.assertEqual(parse_judgement('{"relevant": []}', 2), [False, False])


class ChunkingTests(TestCase):
    def test_ids_are_deterministic_and_numbering_continues(self):
        splitter = make_splitter(50, 10)
        first = chunk_document('d1', 'word ' * 40, title='T', splitter=splitter)
        again = chunk_document('d1', 'word ' * 40, title='T', splitter=splitter)
        self.assertGreater(len(first), 1)
        self.assertEqual([c.point_id for c in first], [c.point_id for c in again])
        later = chunk_document('d1', 'more text', splitter=splitter, start_index=len(first))
        self.assertEqual(later[0].chunk_index, len(first))
        self.assertTrue(first[0].embedding_text().startswith('T\n\n'))
        self.assertEqual(first[0].payload()['doc_id'], 'd1')


class RedactionTests(TestCase):
    def test_provider_identifiers_are_redacted(self):
        from rag.pipeline.generation import redact
        text = redact('limit for org_01abcDEF in org; key gsk_abcdefghijklmnop')
        self.assertNotIn('org_01abcDEF', text)
        self.assertNotIn('gsk_abcdefghijklmnop', text)


class TokenBudgetTests(TestCase):
    def test_waits_only_when_window_is_full(self):
        from rag.pipeline.generation import TokenBudget
        budget = TokenBudget(100, window=0.2)
        self.assertEqual(budget.wait(60), 0.0)
        budget.record(60)
        self.assertEqual(budget.wait(30), 0.0)
        budget.record(30)
        self.assertGreater(budget.wait(30), 0.0)  # 120 > 100: must wait for the window to roll


    def test_estimate_above_the_limit_goes_out_once_the_window_is_empty(self):
        from rag.pipeline.generation import TokenBudget
        budget = TokenBudget(100, window=0.1)
        self.assertEqual(budget.wait(500), 0.0)
        budget.record(50)
        self.assertGreater(budget.wait(500), 0.0)


def _rate_limit(message, retry_after):
    import httpx
    from groq import RateLimitError
    response = httpx.Response(429, headers={'retry-after': str(retry_after)},
                              request=httpx.Request('POST', 'https://api.groq.com'))
    return RateLimitError(message, response=response, body=None)


@override_settings(RAG={'GROQ_API_KEY': 'k', 'FALLBACK_MODELS': ['b', 'c']})
class GroqFallbackTests(TestCase):
    def setUp(self):
        from rag.pipeline import generation
        generation._exhausted_until.clear()
        self.generation = generation
        self.client = mock.Mock()
        patcher = mock.patch.object(generation, 'groq_client', return_value=self.client)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _models_called(self):
        return [c.kwargs['model'] for c in self.client.chat.completions.create.call_args_list]

    def test_daily_limit_falls_back_and_is_remembered(self):
        from rag.pipeline.config import get_settings
        self.client.chat.completions.create.side_effect = [_rate_limit('requests per day (RPD)', 900), 'ok', 'ok2']
        config = get_settings()
        self.assertEqual(self.generation.complete(['a', 'b', 'c'], config, messages=[]), ('ok', 'b'))
        self.assertEqual(self.generation.complete(['a', 'b'], config, messages=[]), ('ok2', 'b'))
        self.assertEqual(self._models_called(), ['a', 'b', 'b'])  # 'a' skipped on the second call

    def test_short_per_minute_limit_is_retried_on_same_model(self):
        from rag.pipeline.config import get_settings
        self.client.chat.completions.create.side_effect = [_rate_limit('tokens per minute (TPM)', 0), 'ok']
        self.assertEqual(self.generation.complete(['a', 'b'], get_settings(), messages=[]), ('ok', 'a'))
        self.assertEqual(self._models_called(), ['a', 'a'])

    def test_all_models_limited_raises(self):
        from rag.pipeline.config import get_settings
        self.client.chat.completions.create.side_effect = _rate_limit('requests per day (RPD)', 900)
        with self.assertRaises(self.generation.GenerationError):
            self.generation.complete(['a', 'b'], get_settings(), messages=[])

    def test_pinned_model_does_not_fall_back(self):
        from rag.pipeline.timing import StageTimer
        self.client.chat.completions.create.side_effect = _rate_limit('requests per day (RPD)', 900)
        with self.assertRaises(self.generation.GenerationError):
            self.generation.generate_answer('q', [], timer=StageTimer(), model='a', fallback=False)
        self.assertEqual(self._models_called(), ['a'])


class TimerTests(TestCase):
    def test_stages_accumulate(self):
        timer = StageTimer()
        with timer.stage('a'):
            pass
        timer.add('a', 5)
        self.assertGreaterEqual(timer.get('a'), 5)
        self.assertIsNone(timer.get('b'))


SQUAD_FIXTURE = {
    'version': '1.1',
    'data': [{
        'title': 'Super_Bowl_50',
        'paragraphs': [{
            'context': 'Super Bowl 50 was won by the Denver Broncos.',
            'qas': [{'id': 'q1', 'question': 'Who won Super Bowl 50?',
                     'answers': [{'text': 'Denver Broncos'}, {'text': 'Denver Broncos'}, {'text': 'Broncos'}]}],
        }],
    }],
}


class DatasetTests(TestCase):
    def test_build_corpus_and_lookup(self):
        with tempfile.TemporaryDirectory() as directory:
            target = datasets.squad_dir(directory)
            target.mkdir(parents=True)
            train = {'version': '1.1', 'data': [{'title': 'Other', 'paragraphs': [
                {'context': 'Another paragraph.', 'qas': [{'id': 't', 'question': 'x?', 'answers': [{'text': 'y'}]}]},
                {'context': 'Super Bowl 50 was won by the Denver Broncos.', 'qas': []},  # duplicate of dev
            ]}]}
            (target / 'dev-v1.1.json').write_text(json.dumps(SQUAD_FIXTURE))
            (target / 'train-v1.1.json').write_text(json.dumps(train))
            result = datasets.build_squad_corpus(directory)
            self.assertEqual(result, {'passages': 2, 'questions': 1, 'path': str(target)})
            passages = list(datasets.iter_passages(directory))
            self.assertEqual(passages[0]['split'], 'dev')
            self.assertEqual(passages[0]['title'], 'Super Bowl 50')
            gold = datasets.lookup_gold(directory, '  who won super bowl 50 ')
            self.assertEqual(gold['context_ids'], {passages[0]['id']})
            self.assertEqual(gold['answers'], ['Denver Broncos', 'Broncos'])
            self.assertIsNone(datasets.lookup_gold(directory, 'unrelated'))
            self.assertEqual(len(list(datasets.iter_passages(directory, limit=1))), 1)


    def test_questions_are_reloaded_when_another_process_replaces_the_file(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(datasets.load_questions(directory), ())  # worker started before the download
            self.assertIsNone(datasets.lookup_gold(directory, 'Old?'))
            target = datasets.squad_dir(directory)
            target.mkdir(parents=True)
            for name in ('Old?', 'A newer question?'):
                datasets._write_jsonl(target / datasets.QUESTIONS_FILE, [
                    {'id': '1', 'question': name, 'answers': ['a'], 'context_id': 'c', 'title': 't'}])
                self.assertEqual(datasets.load_questions(directory)[0]['question'], name)
                self.assertIsNotNone(datasets.lookup_gold(directory, name))
            self.assertIsNone(datasets.lookup_gold(directory, 'Old?'))


class StoreTests(TestCase):
    def setUp(self):
        from qdrant_client import QdrantClient
        self.qdrant = QdrantClient(':memory:')
        self.addCleanup(self.qdrant.close)

    def _losing_client(self, winner_dimension):
        """Reports the collection missing once, then another process creates it."""
        from rag.pipeline import store
        client = mock.Mock(wraps=self.qdrant)
        answers = iter([False])

        def exists(name):
            if next(answers, True):
                return self.qdrant.collection_exists(name)
            store.ensure_collection(name, winner_dimension, client=self.qdrant, payload_indexes=False)
            return False
        client.collection_exists.side_effect = exists
        return client

    def test_losing_the_creation_race_uses_the_winners_collection(self):
        from rag.pipeline import store
        self.assertFalse(store.ensure_collection('c', 4, client=self._losing_client(4), payload_indexes=False))

    def test_losing_the_race_to_another_dimension_still_fails(self):
        from rag.pipeline import store
        with self.assertRaisesMessage(ValueError, '8-d vectors'):
            store.ensure_collection('c', 4, client=self._losing_client(8), payload_indexes=False)

    def test_real_creation_errors_are_not_swallowed(self):
        from rag.pipeline import store
        client = mock.Mock()
        client.collection_exists.return_value = False
        client.create_collection.side_effect = RuntimeError('disk full')
        with self.assertRaisesMessage(RuntimeError, 'disk full'):
            store.ensure_collection('c', 4, client=client, payload_indexes=False)


RAG_TEST = {'GROQ_API_KEY': 'k', 'WARMUP': False}


@override_settings(RAG=RAG_TEST)
class UploadIndexTests(TestCase):
    """Upload, failure and deletion against a real in-memory Qdrant; only the models are faked."""

    def setUp(self):
        from types import SimpleNamespace
        import numpy as np
        from django.core.files.storage import FileSystemStorage
        from qdrant_client import QdrantClient
        from rag.models import UploadedDocument
        self.qdrant = QdrantClient(':memory:')
        self.addCleanup(self.qdrant.close)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        sparse = SimpleNamespace(indices=np.array([1]), values=np.array([1.0]))
        for patcher in (
            mock.patch('rag.pipeline.store.get_client', return_value=self.qdrant),
            mock.patch('rag.pipeline.embedders.embedding_dimension', return_value=2),
            mock.patch('rag.pipeline.embedders.embed_documents', side_effect=lambda t, *a, **k: [[1.0, 0.0]] * len(t)),
            mock.patch('rag.pipeline.embedders.sparse_documents', side_effect=lambda t, *a, **k: [sparse] * len(t)),
            mock.patch.object(UploadedDocument._meta.get_field('file'), 'storage',
                              FileSystemStorage(location=directory.name)),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def _upload(self, text=b'hello world'):
        from django.core.files.uploadedfile import SimpleUploadedFile
        return self.client.post(reverse('rag:upload'), {'file': SimpleUploadedFile('a.txt', text)})

    def _upload_docx(self, *paragraphs):
        from io import BytesIO
        from django.core.files.uploadedfile import SimpleUploadedFile
        from docx import Document
        document = Document()
        for paragraph in paragraphs:
            document.add_paragraph(paragraph)
        buffer = BytesIO()
        document.save(buffer)
        return self.client.post(reverse('rag:upload'), {
            'file': SimpleUploadedFile('sample.docx', buffer.getvalue()),
        })

    def test_docx_load_preserves_paragraphs(self):
        from pathlib import Path
        from docx import Document
        from rag.pipeline.ingest import load_upload
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'sample.DOCX'
            document = Document()
            document.add_paragraph('First paragraph.')
            document.add_paragraph('Second paragraph.')
            document.save(path)
            self.assertEqual(load_upload(path), [(None, 'First paragraph.\n\nSecond paragraph.')])

    def test_docx_upload_is_indexed(self):
        from rag.models import UploadedDocument
        response = self._upload_docx('One paragraph.')
        self.assertEqual(response.status_code, 200)
        document = UploadedDocument.objects.get()
        self.assertEqual((document.status, document.pages, document.chunks), ('READY', 1, 1))
        self.assertEqual(self._points(), 1)

    def test_empty_docx_fails_without_indexing(self):
        from rag.models import UploadedDocument
        response = self._upload_docx('   ')
        self.assertEqual(response.status_code, 400)
        self.assertIn('No extractable text found', response.json()['error'])
        self.assertEqual(UploadedDocument.objects.get().status, 'FAILED')
        self.assertEqual(self._points(), 0)

    def _points(self):
        from rag.pipeline.config import get_settings
        name = get_settings().upload_collection
        return self.qdrant.count(name).count if self.qdrant.collection_exists(name) else 0

    def test_delete_uses_the_collection_recorded_at_ingestion(self):
        from pathlib import Path
        from rag.models import UploadedDocument
        response = self._upload()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self._points(), 1)
        document = UploadedDocument.objects.get()
        path = Path(document.file.path)
        self.assertTrue(path.exists())
        with override_settings(RAG={**RAG_TEST, 'EMBEDDING_MODEL': 'some/other-model'}):
            deleted = self.client.post(reverse('rag:delete_upload', args=[document.pk]))
        self.assertEqual(deleted.status_code, 200)
        self.assertEqual(self._points(), 0)
        self.assertFalse(path.exists())

    def test_failed_ingestion_leaves_nothing_searchable(self):
        from rag.models import UploadedDocument
        from rag.pipeline import store
        real, calls = store.upsert_chunks, []

        def fail_on_second_batch(*args, **kwargs):
            calls.append(1)
            if len(calls) == 2:
                raise RuntimeError('connection lost')
            real(*args, **kwargs)
            self.assertEqual(self._points(), 128)
        with mock.patch('rag.pipeline.store.upsert_chunks', side_effect=fail_on_second_batch), \
                self.assertLogs('rag.views', 'ERROR'):
            response = self._upload(b'some words here. ' * 12000)
        self.assertEqual(response.status_code, 500)
        self.assertEqual(len(calls), 2)
        self.assertEqual(self._points(), 0)
        document = UploadedDocument.objects.get()
        self.assertEqual((document.status, document.ingestion.status), ('FAILED', 'FAILED'))


class PrivateUploadTests(TestCase):
    def test_uploads_are_stored_outside_the_public_media_root(self):
        from pathlib import Path
        from django.conf import settings
        from rag.models import UploadedDocument
        location = Path(UploadedDocument._meta.get_field('file').storage.location).resolve()
        self.assertFalse(location.is_relative_to(Path(settings.MEDIA_ROOT).resolve()))


@override_settings(RAG=RAG_TEST)
class BackgroundJudgeTests(TestCase):
    """The executor is replaced by a Future the test completes by hand."""

    def setUp(self):
        from concurrent.futures import Future
        from rag.pipeline.retrieval import RetrievedChunk
        self.future = Future()
        self.pool = [
            RetrievedChunk(point_id=str(i), doc_id=f'd{i}', title='T', text='t', source='squad', chunk_index=0,
                           page=None, score=1.0)
            for i in range(4)
        ]
        answer = {'answer': 'x', 'model': 'm', 'prompt_tokens': 1, 'completion_tokens': 1}
        for target, value in (('store.collection_exists', True), ('service.retrieve', (self.pool[:2], self.pool)),
                              ('service.generate_answer', answer), ('service._EXECUTOR.submit', self.future)):
            patcher = mock.patch(f'rag.pipeline.{target}', return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _ask(self):
        return self.client.post(reverse('rag:ask'), {'question': 'q', 'k': 2}, content_type='application/json').json()

    def _quality(self, pk):
        return self.client.get(reverse('rag:query_quality', args=[pk]))

    def test_answer_does_not_wait_and_scores_arrive_later(self):
        result = self._ask()  # would hang here if it waited for the judge
        self.assertEqual((result['answer'], result['quality_pending'], result['metrics']), ('x', True, {}))
        self.assertTrue(self._quality(result['id']).json()['quality_pending'])
        self.future.set_result([False, True, True, False])
        quality = self._quality(result['id']).json()
        self.assertFalse(quality['quality_pending'])
        self.assertEqual((quality['metric_source'], quality['relevance']), ('llm_judge', [False, True]))
        self.assertEqual((quality['metrics']['precision_at_k'], quality['metrics']['recall_at_k']), (0.5, 0.5))
        self.assertEqual((quality['metrics']['mrr'], quality['metrics']['hit_at_k']), (0.5, 1.0))

    def test_failed_judge_ends_pending_without_scores(self):
        result = self._ask()
        self.future.set_exception(RuntimeError('limit for org_01abcDEF'))
        quality = self._quality(result['id']).json()
        self.assertEqual((quality['quality_pending'], quality['metric_source'], quality['metrics']), (False, None, {}))
        self.assertNotIn('org_01abcDEF', quality['error'])

    def test_scores_are_private_to_the_visitor_who_asked(self):
        result = self._ask()
        self.client.session.flush()
        self.client.cookies.clear()
        self.assertEqual(self._quality(result['id']).status_code, 404)


FAKE_RESULT = {
    'id': 1, 'answer': 'Denver Broncos [1]', 'error': None, 'llm_model': 'm', 'tokens': None,
    'latency_ms': {'embed': 10, 'search': 5, 'retrieval': 15, 'total': 400}, 'metric_source': 'gold',
    'metrics': {'precision_at_k': 0.2}, 'gold_answers': ['Denver Broncos'], 'mode': 'hybrid_rerank', 'k': 5,
    'scope': 'corpus', 'sources': [],
}


@override_settings(RAG={'QDRANT_PATH': tempfile.mkdtemp(), 'DATASET_DIR': tempfile.mkdtemp(), 'GROQ_API_KEY': '', 'WARMUP': False})
class ViewTests(TestCase):
    def test_workspace_renders(self):
        response = self.client.get(reverse('rag:workspace'))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'GROQ_API_KEY is not set')

    def test_ask_validates_input(self):
        url = reverse('rag:ask')
        self.assertEqual(self.client.post(url, 'not json', content_type='application/json').status_code, 400)
        self.assertEqual(self.client.post(url, {'question': ''}, content_type='application/json').status_code, 400)
        self.assertEqual(self.client.post(url, {'question': 'q', 'mode': 'bad'},
                                          content_type='application/json').status_code, 400)
        self.assertEqual(self.client.post(url, {'question': 'q', 'k': 99},
                                          content_type='application/json').status_code, 400)

    def test_ask_rejects_wrong_json_types(self):
        for body in ('[]', '"text"', '7', 'null', '{"question": 7}', '{"question": null}', '{"question": ["q"]}',
                     '{"question": "q", "k": Infinity}', '{"question": "q", "k": [5]}',
                     '{"question": "q", "scope": "uploads", "document": "abc"}',
                     '{"question": "q", "scope": "uploads", "document": {"id": 1}}'):
            with self.subTest(body=body):
                response = self.client.post(reverse('rag:ask'), body, content_type='application/json')
                self.assertEqual(response.status_code, 400)
                self.assertIn('error', response.json())

    def test_internal_errors_are_not_shown_to_the_visitor(self):
        with mock.patch('rag.views.answer_question', side_effect=RuntimeError('http://qdrant:6333 refused')), \
                self.assertLogs('rag.views', 'ERROR'):
            response = self.client.post(reverse('rag:ask'), {'question': 'q'}, content_type='application/json')
        self.assertEqual(response.status_code, 500)
        self.assertNotIn('qdrant', response.content.decode())

    def _owner(self):
        import hashlib
        self.client.get(reverse('rag:workspace'))
        return hashlib.sha256(self.client.session['rag_owner'].encode()).hexdigest()

    def test_workspace_embeds_documents_as_json(self):
        from rag.models import UploadedDocument
        UploadedDocument.objects.create(owner=self._owner(), title="it's </script><script>x.txt", file='x.txt',
                                        status='FAILED')
        html = self.client.get(reverse('rag:workspace')).content.decode()
        start = html.index('>', html.index('id="documents-data"')) + 1
        documents = json.loads(html[start:html.index('</script>', start)])
        self.assertEqual(documents[0]['title'], "it's </script><script>x.txt")
        self.assertIsNone(documents[0]['ingest_ms'])

    def test_ask_passes_owner_scope_and_returns_result(self):
        with mock.patch('rag.views.answer_question', return_value=FAKE_RESULT) as answer:
            response = self.client.post(reverse('rag:ask'), {'question': 'Who won?', 'k': 3, 'mode': 'dense'},
                                        content_type='application/json')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()['answer'], 'Denver Broncos [1]')
        kwargs = answer.call_args.kwargs
        self.assertEqual((kwargs['scope'], kwargs['mode'], kwargs['k']), ('corpus', 'dense', 3))
        self.assertEqual(len(kwargs['owner']), 64)

    def test_upload_rejects_unsupported_types(self):
        from django.core.files.uploadedfile import SimpleUploadedFile
        response = self.client.post(reverse('rag:upload'), {'file': SimpleUploadedFile('x.exe', b'MZ')})
        self.assertEqual(response.status_code, 400)

    def test_cannot_query_someone_elses_document(self):
        from rag.models import UploadedDocument
        other = UploadedDocument.objects.create(owner='someone-else', title='t', file='x.txt', status='READY')
        response = self.client.post(reverse('rag:ask'), {'question': 'q', 'scope': 'uploads', 'document': other.pk},
                                    content_type='application/json')
        self.assertEqual(response.status_code, 404)

    def test_metrics_endpoint_aggregates_logs(self):
        for total, precision in ((100, 0.2), (300, 0.4)):
            QueryLog.objects.create(scope='corpus', question='q', mode='dense', top_k=5, embedding_model='m',
                                    retrieval_ms=total / 10, total_ms=total, metric_source='gold',
                                    precision_at_k=precision, recall_at_k=1.0)
        with mock.patch('rag.views.store.count', return_value=0):
            data = self.client.get(reverse('rag:metrics')).json()
        self.assertEqual(data['queries']['count'], 2)
        self.assertAlmostEqual(data['queries']['latency']['total']['p50'], 200)
        self.assertAlmostEqual(data['queries']['quality']['gold']['precision_at_k'], 0.3)
        self.assertEqual(data['queries']['quality']['llm_judge']['n'], 0)

    def _log(self, **fields):
        return QueryLog.objects.create(**{'scope': 'corpus', 'question': 'q', 'mode': 'dense', 'top_k': 5,
                                          'embedding_model': 'm', 'total_ms': 100, **fields})

    def _metrics(self, **params):
        with mock.patch('rag.views.store.count', return_value=0):
            return self.client.get(reverse('rag:metrics'), params).json()['queries']

    def test_metrics_never_return_other_visitors_questions(self):
        owner = self._owner()
        self._log(owner='someone-else', question='their private question', scope='uploads')
        self._log(owner=owner, question='my question', scope='uploads')
        queries = self._metrics()
        self.assertEqual([q['question'] for q in queries['recent']], ['my question'])
        self.assertEqual(queries['count'], 2)  # anonymous aggregates still cover everyone
        self.assertEqual(self._metrics(scope='uploads')['count'], 1)  # "My documents" means mine

    def test_quality_is_never_averaged_across_different_k(self):
        self._log(top_k=5, metric_source='gold', precision_at_k=0.2)
        self._log(top_k=10, metric_source='gold', precision_at_k=0.1)
        queries = self._metrics()
        self.assertEqual((queries['quality_k'], queries['available_k']), (5, [5, 10]))
        self.assertAlmostEqual(queries['quality']['gold']['precision_at_k'], 0.2)
        queries = self._metrics(k=10)
        self.assertEqual((queries['quality_k'], queries['quality']['gold']['n']), (10, 1))
        self.assertAlmostEqual(queries['quality']['gold']['precision_at_k'], 0.1)
        self.assertEqual(self._metrics(k='junk')['quality_k'], 5)
