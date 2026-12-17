"""Answer generation on Groq's free tier.

Free-tier limits are per model: requests and tokens per minute, and requests
per day (100/day at the time of writing). ``complete`` handles both:

* a per-minute 429 with a short ``retry-after`` is waited out and retried;
* a per-day 429 (or a long wait) marks the model exhausted until its reset and
  the request moves to the next model in ``GROQ_FALLBACK_MODELS``, so live
  traffic keeps flowing on the combined free quota of several models.
"""
import re
import threading
import time
from collections import deque
from functools import lru_cache

from .config import get_settings

SYSTEM_PROMPT = (
    'You answer questions using only the numbered context passages. '
    'Give the shortest correct answer: a name, number, date or short phrase where possible, '
    'at most two sentences otherwise. Cite the passages you used like [1] or [2][3]. '
    'If the context does not contain the answer, reply exactly: "I don\'t know based on the provided documents."'
)


# gpt-oss sometimes cites as 【1】 or 【1†L1-L3】; show every citation as [1].
_FANCY_CITATION = re.compile(r'【(\d+)[^】]*】')


def redact(text):
    """Provider errors carry account identifiers (org ids); keep them out of logs,
    the dashboard and exported results."""
    text = re.sub(r'org_[A-Za-z0-9]+', 'org_[redacted]', str(text))
    return re.sub(r'\b(gsk|sk)_[A-Za-z0-9_-]{8,}', '[redacted-key]', text)


def clean_answer(text):
    return _FANCY_CITATION.sub(r'[\1]', text or '').strip()


class GenerationError(RuntimeError):
    pass


MAX_INLINE_WAIT_S = 20
_exhausted_until = {}  # model -> time.monotonic() when it may be tried again
_exhausted_lock = threading.Lock()


@lru_cache(maxsize=2)
def _client(api_key):
    from groq import Groq
    # Rate limits are handled in complete(); the SDK still retries 5xx/connection errors.
    return Groq(api_key=api_key, max_retries=2, timeout=60)


def groq_client(config=None):
    config = config or get_settings()
    if not config.groq_api_key:
        raise GenerationError('GROQ_API_KEY is not set. Add a free key from console.groq.com to .env.')
    return _client(config.groq_api_key)


def model_options(model, config):
    """Per-family request options for Groq's reasoning models: keep gpt-oss
    reasoning short (it counts against the per-minute token budget) and keep
    Qwen3 thinking out of the returned text."""
    if model.startswith('openai/gpt-oss'):
        return {'reasoning_effort': config.reasoning_effort}
    if 'qwen3' in model:
        return {'reasoning_format': 'hidden'}
    return {}


class TokenBudget:
    """Client-side pacing under a tokens-per-minute limit.

    Batch jobs (offline evaluation) wait here *before* calling Groq instead of
    hitting 429s, so the generation latency they record is the model's, not the
    rate limiter's. The time spent waiting is reported separately."""

    def __init__(self, tokens_per_minute, window=60.0):
        self.limit, self.window = tokens_per_minute, window
        self.used = deque()  # (timestamp, tokens)
        self.lock = threading.Lock()

    def _in_window(self, now):
        while self.used and now - self.used[0][0] >= self.window:
            self.used.popleft()
        return sum(tokens for _, tokens in self.used)

    def wait(self, estimate):
        """Block until ``estimate`` tokens fit in the window; return seconds waited.
        An estimate above the whole limit can never fit, so it goes out as soon as
        the window is empty."""
        waited = 0.0
        while True:
            with self.lock:
                now = time.monotonic()
                used = self._in_window(now)  # also drops expired entries from self.used
                if not self.used or used + estimate <= self.limit:
                    return waited
                pause = self.window - (now - self.used[0][0]) + 0.05
            time.sleep(pause)
            waited += pause

    def record(self, tokens):
        with self.lock:
            self.used.append((time.monotonic(), tokens))


def _retry_after(exc, default):
    try:
        return float(exc.response.headers.get('retry-after'))
    except (AttributeError, TypeError, ValueError):
        return default


def _mark_exhausted(model, seconds):
    with _exhausted_lock:
        _exhausted_until[model] = time.monotonic() + seconds


def _is_exhausted(model):
    with _exhausted_lock:
        return _exhausted_until.get(model, 0) > time.monotonic()


def complete(models, config, **request):
    """Chat completion on the first model that is not rate-limited.
    Returns (response, model_used); raises GenerationError if all are limited."""
    from groq import RateLimitError

    client = groq_client(config)
    errors = []
    for model in dict.fromkeys(models):  # ordered, de-duplicated
        if _is_exhausted(model):
            errors.append(f'{model}: rate-limited earlier')
            continue
        for attempt in range(2):
            try:
                return client.chat.completions.create(
                    model=model, **request, **model_options(model, config),
                ), model
            except RateLimitError as exc:
                wait = _retry_after(exc, default=5.0)
                daily = 'per day' in str(exc)
                if daily or wait > MAX_INLINE_WAIT_S or attempt:
                    _mark_exhausted(model, wait if daily or wait > MAX_INLINE_WAIT_S else 10)
                    errors.append(f'{model}: {"daily" if daily else "per-minute"} limit, retry in {wait:.0f}s')
                    break
                time.sleep(wait)
            except Exception as exc:  # groq.APIError subclasses; keep the message, drop the traceback
                raise GenerationError(f'Groq request failed ({type(exc).__name__}): {redact(exc)}') from exc
    raise GenerationError('Groq RateLimitError: all free-tier models are rate-limited (' + '; '.join(errors) + ')')


def format_context(chunks, max_chars=1500):
    blocks = []
    for number, chunk in enumerate(chunks, start=1):
        where = f'{chunk.title}' + (f', page {chunk.page}' if chunk.page else '')
        blocks.append(f'[{number}] ({where})\n{chunk.text[:max_chars]}')
    return '\n\n'.join(blocks)


def generate_answer(question, chunks, *, timer, config=None, model=None, fallback=True):
    """``fallback=False`` pins one model (offline evaluation must not mix models)."""
    config = config or get_settings()
    models = [model or config.groq_model] + (list(config.fallback_models) if fallback else [])
    messages = [
        {'role': 'system', 'content': SYSTEM_PROMPT},
        {'role': 'user', 'content': f'Context:\n{format_context(chunks)}\n\nQuestion: {question}'},
    ]
    with timer.stage('generate'):
        response, model = complete(models, config, messages=messages, temperature=0.1, max_tokens=700)
    usage = response.usage
    return {
        'total_tokens': getattr(usage, 'total_tokens', None),
        'answer': clean_answer(response.choices[0].message.content),
        'model': model,
        'prompt_tokens': getattr(usage, 'prompt_tokens', None),
        'completion_tokens': getattr(usage, 'completion_tokens', None),
    }
