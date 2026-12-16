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
