"""Retrieval and answer metrics. Pure functions, no model calls.

Retrieval metrics take ``relevance``: one boolean per retrieved chunk in rank
order, and ``total_relevant``: how many relevant items exist (the number of
gold passages for labelled questions, or the relevant items in the judged
candidate pool for LLM-judged questions).
"""
import math
import re
import unicodedata
from collections import Counter


def precision_at_k(relevance, k):
    """Share of the retrieved top-k that is relevant. When the scope holds
    fewer than k chunks (a one-page upload), divide by what was retrieved."""
    retrieved = min(k, len(relevance))
    if retrieved <= 0:
        return 0.0
    return sum(bool(r) for r in relevance[:k]) / retrieved


def recall_at_k(relevance, total_relevant, k):
    if total_relevant <= 0:
        return None
    return min(sum(bool(r) for r in relevance[:k]), total_relevant) / total_relevant


def hit_at_k(relevance, k):
    return 1.0 if any(relevance[:k]) else 0.0


def reciprocal_rank(relevance, k):
    for rank, relevant in enumerate(relevance[:k], start=1):
        if relevant:
            return 1.0 / rank
    return 0.0


def average_precision(relevance, total_relevant, k):
    """Rank-aware context precision (the AP@k formulation RAGAS uses)."""
    hits, score = 0, 0.0
    for rank, relevant in enumerate(relevance[:k], start=1):
        if relevant:
            hits += 1
            score += hits / rank
    denominator = min(total_relevant, k) if total_relevant else hits
    return score / denominator if denominator else 0.0


def ndcg_at_k(relevance, total_relevant, k):
    dcg = sum(1.0 / math.log2(rank + 1) for rank, rel in enumerate(relevance[:k], start=1) if rel)
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(total_relevant, k) + 1))
    return dcg / ideal if ideal else 0.0


def gold_relevance(retrieved_doc_ids, gold_doc_ids):
    return [doc_id in gold_doc_ids for doc_id in retrieved_doc_ids]


def retrieval_metrics(relevance, total_relevant, k):
    return {
        'precision_at_k': precision_at_k(relevance, k),
        'recall_at_k': recall_at_k(relevance, total_relevant, k),
        'hit_at_k': hit_at_k(relevance, k),
        'mrr': reciprocal_rank(relevance, k),
        'context_precision': average_precision(relevance, total_relevant, k),
        'ndcg_at_k': ndcg_at_k(relevance, total_relevant, k),
    }


def gold_retrieval_metrics(retrieved_doc_ids, gold_doc_ids, k):
    """Labelled metrics. The labels are per passage but results are chunks, so a
    gold passage split into several chunks can appear more than once. Recall, AP
    and nDCG credit each gold passage only at its first rank (otherwise they can
    exceed 1); precision@k stays chunk-level: every gold chunk is useful context."""
    metrics = retrieval_metrics(gold_relevance(retrieved_doc_ids, gold_doc_ids), len(gold_doc_ids), k)
    credited, seen = [], set()
    for doc_id in retrieved_doc_ids:
        credited.append(doc_id in gold_doc_ids and doc_id not in seen)
        seen.add(doc_id)
    metrics['recall_at_k'] = recall_at_k(credited, len(gold_doc_ids), k)
    metrics['context_precision'] = average_precision(credited, len(gold_doc_ids), k)
    metrics['ndcg_at_k'] = ndcg_at_k(credited, len(gold_doc_ids), k)
    return metrics


# --- answer metrics (official SQuAD normalisation) ---

_CITATION = re.compile(r'[\[【]\d+[^\]】]*[\]】]')


def normalize_answer(text):
    """Official SQuAD normalisation, extended to Unicode punctuation: LLMs emit
    typographic hyphens and quotes (Miller\u2011Rabin, \u2019) that ASCII-only
    stripping would count as mismatches."""
    text = unicodedata.normalize('NFKC', _CITATION.sub(' ', text)).lower()
    text = ''.join(ch for ch in text if not unicodedata.category(ch).startswith('P'))
    text = re.sub(r'\b(a|an|the)\b', ' ', text)
    return ' '.join(text.split())


def exact_match(prediction, answers):
    prediction = normalize_answer(prediction)
    return float(any(prediction == normalize_answer(a) for a in answers))


def _f1(prediction, answer):
    predicted = normalize_answer(prediction).split()
    gold = normalize_answer(answer).split()
    common = Counter(predicted) & Counter(gold)
    overlap = sum(common.values())
    if not predicted or not gold or not overlap:
        return 0.0
    precision, recall = overlap / len(predicted), overlap / len(gold)
    return 2 * precision * recall / (precision + recall)


def f1_score(prediction, answers):
    return max((_f1(prediction, a) for a in answers), default=0.0)


def answer_contains(prediction, answers):
    """1 when a normalized gold answer appears inside the generated answer.
    Fairer than EM for an LLM that answers in a full sentence."""
    prediction = normalize_answer(prediction)
    return float(any(normalize_answer(a) and normalize_answer(a) in prediction for a in answers))


def answer_metrics(prediction, answers):
    return {
        'exact_match': exact_match(prediction, answers),
        'f1': f1_score(prediction, answers),
        'answer_contains': answer_contains(prediction, answers),
    }


# --- aggregation ---

def percentile(values, q):
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    position = (len(values) - 1) * q / 100
    lower, upper = math.floor(position), math.ceil(position)
    if lower == upper:
        return values[lower]
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def latency_summary(values):
    values = [v for v in values if v is not None]
    if not values:
        return None
    return {
        'n': len(values),
        'mean': sum(values) / len(values),
        'p50': percentile(values, 50),
        'p95': percentile(values, 95),
        'p99': percentile(values, 99),
        'max': max(values),
    }


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None
