import json
import tempfile
from unittest import mock

from django.test import TestCase

from rag.pipeline import datasets, metrics
from rag.pipeline.chunking import chunk_document, make_splitter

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
