import json
import tempfile
from unittest import mock

from django.test import TestCase, override_settings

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


class PrivateUploadTests(TestCase):
    def test_uploads_are_stored_outside_the_public_media_root(self):
        from pathlib import Path
        from django.conf import settings
        from rag.models import UploadedDocument
        location = Path(UploadedDocument._meta.get_field('file').storage.location).resolve()
        self.assertFalse(location.is_relative_to(Path(settings.MEDIA_ROOT).resolve()))
