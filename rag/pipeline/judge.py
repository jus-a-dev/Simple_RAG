"""LLM relevance judge for questions without ground truth (uploaded documents,
or free-form questions on the corpus).

One Groq call labels every chunk in the candidate pool as relevant or not.
precision@k comes from the top-k labels; recall@k is *pooled recall*: relevant
chunks in the top k divided by relevant chunks in the whole judged pool (the
TREC pooling approximation, since true recall needs labels for every chunk).
"""
import json
import re

from .config import get_settings
from .generation import GenerationError, complete

JUDGE_PROMPT = (
    'You grade search results. For the question, decide for each numbered passage whether it '
    'contains information that helps answer the question. Respond with JSON only: '
    '{"relevant": [passage numbers]}. Use [] when none are relevant.'
)


def judge_relevance(question, chunks, *, timer, config=None, max_chars=600):
    config = config or get_settings()
    if not chunks:
        return []
    passages = '\n\n'.join(
        f'[{number}] {chunk.title}: {chunk.text[:max_chars]}' for number, chunk in enumerate(chunks, start=1)
    )
    try:
        with timer.stage('judge'):
            response, _ = complete(
                [config.judge_model, *config.fallback_models], config,
                messages=[
                    {'role': 'system', 'content': JUDGE_PROMPT},
                    {'role': 'user', 'content': f'Question: {question}\n\nPassages:\n{passages}'},
                ],
                temperature=0, max_tokens=400, response_format={'type': 'json_object'},
            )
    except GenerationError as exc:
        raise GenerationError(f'Relevance judge unavailable: {exc}') from exc
    return parse_judgement(response.choices[0].message.content or '', len(chunks))


def parse_judgement(content, count):
    try:
        numbers = json.loads(content).get('relevant', [])
    except (ValueError, AttributeError):
        numbers = re.findall(r'\d+', content)
    relevant = set()
    for value in numbers:
        try:
            number = int(value)
        except (TypeError, ValueError):
            continue
        if 1 <= number <= count:
            relevant.add(number)
    return [number in relevant for number in range(1, count + 1)]
