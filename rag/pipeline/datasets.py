"""SQuAD v1.1 as a labelled RAG corpus.

SQuAD ships every question with the paragraph that answers it and with
human-written answer spans. That gives us, without building a golden set:

* a corpus of ~20.9K unique Wikipedia paragraphs (train + dev),
* relevance labels (question -> gold paragraph) for precision@k / recall@k,
* reference answers for Exact Match / F1 on the generated answer.

Evaluation questions come only from the official dev split.
"""
import hashlib
import json
import os
import random
import re
import tempfile
import urllib.request
from functools import lru_cache
from pathlib import Path

SQUAD_URLS = {
    'train': 'https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v1.1.json',
    'dev': 'https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json',
}
PASSAGES_FILE = 'passages.jsonl'
QUESTIONS_FILE = 'questions.jsonl'


class DatasetError(RuntimeError):
    pass


def squad_dir(dataset_dir):
    return Path(dataset_dir) / 'squad'


def context_id(text):
    return 'sq_' + hashlib.sha1(text.encode('utf-8')).hexdigest()[:16]


def _download(url, destination, timeout=120):
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={'User-Agent': 'simple-rag-dataset-loader'})
    handle, temporary = tempfile.mkstemp(dir=destination.parent, suffix='.part')
    try:
        with os.fdopen(handle, 'wb') as output, urllib.request.urlopen(request, timeout=timeout) as response:
            while block := response.read(1 << 20):
                output.write(block)
        with open(temporary, encoding='utf-8') as check:
            data = json.load(check)
        if not isinstance(data.get('data'), list) or not data['data']:
            raise DatasetError(f'{url} did not contain SQuAD data.')
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)


def download_squad(dataset_dir, force=False, log=print):
    """Download the raw SQuAD v1.1 files and build passages/questions JSONL."""
    target = squad_dir(dataset_dir)
    for split, url in SQUAD_URLS.items():
        path = target / f'{split}-v1.1.json'
        if force or not path.exists():
            log(f'Downloading SQuAD {split} split from {url}')
            _download(url, path)
        else:
            log(f'Using cached {path}')
    return build_squad_corpus(dataset_dir)


def build_squad_corpus(dataset_dir):
    target = squad_dir(dataset_dir)
    passages = {}
    questions = []
    # Dev first: a truncated corpus (--limit) still contains every gold paragraph
    # needed by the evaluation questions.
    for split in ('dev', 'train'):
        with open(target / f'{split}-v1.1.json', encoding='utf-8') as file:
            articles = json.load(file)['data']
        for article in articles:
            title = article['title'].replace('_', ' ')
            for paragraph in article['paragraphs']:
                text = paragraph['context'].strip()
                pid = context_id(text)
                passages.setdefault(pid, {'id': pid, 'title': title, 'text': text, 'split': split})
                if split != 'dev':
                    continue
                for qa in paragraph['qas']:
                    answers = list(dict.fromkeys(a['text'].strip() for a in qa['answers'] if a['text'].strip()))
                    if answers:
                        questions.append({
                            'id': qa['id'], 'question': qa['question'].strip(),
                            'answers': answers, 'context_id': pid, 'title': title,
                        })
    _write_jsonl(target / PASSAGES_FILE, passages.values())
    _write_jsonl(target / QUESTIONS_FILE, questions)
    return {'passages': len(passages), 'questions': len(questions), 'path': str(target)}


def _write_jsonl(path, rows):
    handle, temporary = tempfile.mkstemp(dir=path.parent, suffix='.part')
    try:
        with os.fdopen(handle, 'w', encoding='utf-8') as file:
            for row in rows:
                file.write(json.dumps(row, ensure_ascii=False) + '\n')
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)


def iter_passages(dataset_dir, limit=None):
    path = squad_dir(dataset_dir) / PASSAGES_FILE
    if not path.exists():
        raise DatasetError('SQuAD corpus not found. Run: python manage.py rag_download_squad')
    with open(path, encoding='utf-8') as file:
        for index, line in enumerate(file):
            if limit is not None and index >= limit:
                return
            yield json.loads(line)


def count_passages(dataset_dir):
    path = squad_dir(dataset_dir) / PASSAGES_FILE
    if not path.exists():
        return 0
    with open(path, encoding='utf-8') as file:
        return sum(1 for _ in file)


def _questions_version(dataset_dir):
    """Cache key for the questions file. The dataset is usually built by a
    management command while web workers run, so each process must notice a new
    or replaced file instead of keeping what it read first."""
    path = squad_dir(dataset_dir) / QUESTIONS_FILE
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return str(path), stat.st_mtime_ns, stat.st_size


@lru_cache(maxsize=2)
def _load_questions(version):
    with open(version[0], encoding='utf-8') as file:
        return tuple(json.loads(line) for line in file)


def load_questions(dataset_dir):
    version = _questions_version(dataset_dir)
    return _load_questions(version) if version else ()


def normalize_question(text):
    return re.sub(r'\s+', ' ', re.sub(r'[^\w\s]', '', text.lower())).strip()


@lru_cache(maxsize=2)
def _question_index(version):
    index = {}
    for row in _load_questions(version):
        entry = index.setdefault(normalize_question(row['question']), {
            'question': row['question'], 'context_ids': set(), 'answers': [],
        })
        entry['context_ids'].add(row['context_id'])
        entry['answers'].extend(a for a in row['answers'] if a not in entry['answers'])
    return index


def question_index(dataset_dir):
    """Map a normalized question to its labels, so live chat can score any
    SQuAD dev question it recognises against ground truth."""
    version = _questions_version(dataset_dir)
    return _question_index(version) if version else {}


def lookup_gold(dataset_dir, question):
    return question_index(dataset_dir).get(normalize_question(question))


def sample_questions(dataset_dir, n, seed=13, allowed_context_ids=None):
    rows = [
        row for row in load_questions(str(dataset_dir))
        if allowed_context_ids is None or row['context_id'] in allowed_context_ids
    ]
    random.Random(seed).shuffle(rows)
    return rows[:n]
