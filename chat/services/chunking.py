import hashlib
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from langchain_core.documents import Document
from langchain_text_splitters import (
    CharacterTextSplitter, MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter,
)


DEFAULT_CHUNKING = {
    'strategy': 'recursive',
    'chunk_size': 1000,
    'chunk_overlap': 200,
    'tokenizer_name': '',
    'semantic_threshold': 0.5,
    'sentence_group_size': 3,
    'additional_parameters': {},
}
PDF_STRATEGIES = {
    'recursive': 'Recursive character',
    'character': 'Character',
    'token': 'Token',
    'sentence': 'Sentence',
    'semantic': 'Semantic',
}


class ChunkingConfigurationError(ValueError):
    pass


def effective_chunking_configuration(configuration):
    strategy = configuration['strategy']
    effective = {'strategy': strategy}
    if strategy != 'sentence':
        effective['chunk_size'] = configuration['chunk_size']
    if strategy in ('recursive', 'character', 'token', 'sentence'):
        effective['chunk_overlap'] = configuration['chunk_overlap']
    if strategy == 'recursive':
        effective['separators'] = configuration['additional_parameters'].get('separators', ['\n\n', '\n', ' ', ''])
    elif strategy == 'character':
        effective['separator'] = configuration['additional_parameters'].get('separator', '\n\n')
    elif strategy == 'token':
        effective['tokenizer_name'] = configuration['tokenizer_name']
    elif strategy == 'sentence':
        effective['sentence_group_size'] = configuration['sentence_group_size']
    elif strategy == 'semantic':
        effective['semantic_threshold'] = configuration['semantic_threshold']
    return effective


def validate_chunking_configuration(strategy, configuration):
    if strategy not in (*PDF_STRATEGIES, 'markdown'):
        raise ChunkingConfigurationError('Unknown chunking strategy.')
    size = configuration['chunk_size']
    overlap = configuration['chunk_overlap']
    group = configuration['sentence_group_size']
    threshold = configuration['semantic_threshold']
    if size < 1 or overlap < 0 or group < 1:
        raise ChunkingConfigurationError('Chunk size and sentence group must be positive; overlap cannot be negative.')
    if not math.isfinite(threshold) or not -1 <= threshold <= 1:
        raise ChunkingConfigurationError('Semantic threshold must be between -1 and 1.')
    if strategy in ('recursive', 'character', 'token') and overlap >= size:
        raise ChunkingConfigurationError('Chunk overlap must be smaller than chunk size.')
    if strategy == 'sentence' and overlap >= group:
        raise ChunkingConfigurationError('Sentence overlap must be smaller than the sentence group.')
    if strategy == 'semantic' and overlap:
        raise ChunkingConfigurationError('Semantic chunking does not support overlap.')
    if strategy == 'token' and not configuration['tokenizer_name'].strip():
        raise ChunkingConfigurationError('Token chunking requires a tokenizer name.')
    parameters = configuration['additional_parameters']
    if not isinstance(parameters, dict):
        raise ChunkingConfigurationError('Additional parameters must be a JSON object.')
    allowed = {'recursive': {'separators'}, 'character': {'separator'}}.get(strategy, set())
    if set(parameters) - allowed:
        raise ChunkingConfigurationError('Unsupported additional chunking parameters.')
    if 'separators' in parameters and (
        not isinstance(parameters['separators'], list)
        or not parameters['separators']
        or any(not isinstance(item, str) for item in parameters['separators'])
    ):
        raise ChunkingConfigurationError('Separators must be a non-empty list of strings.')
    if 'separator' in parameters and not isinstance(parameters['separator'], str):
        raise ChunkingConfigurationError('Separator must be a string.')


@lru_cache(maxsize=4)
def _tokenizer(name):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(name)


@lru_cache(maxsize=1)
def _sentence_tokenizer():
    from nltk.tokenize import PunktTokenizer
    try:
        return PunktTokenizer('english')
    except LookupError as exc:
        raise ChunkingConfigurationError(
            'NLTK sentence data is missing; install punkt_tab using python -m nltk.downloader punkt_tab.'
        ) from exc


def _sentence_spans(text):
    return list(_sentence_tokenizer().span_tokenize(text))


def _sentence_chunks(document, group_size, overlap):
    spans = _sentence_spans(document.page_content)
    chunks = []
    for offset in range(0, len(spans), group_size - overlap):
        group = spans[offset:offset + group_size]
        start, end = group[0][0], group[-1][1]
        chunks.append(Document(
            page_content=document.page_content[start:end],
            metadata={**document.metadata, 'start_index': start},
        ))
        if offset + group_size >= len(spans):
            break
    return chunks


def _semantic_chunks(document, configuration, embeddings):
    if embeddings is None:
        raise ChunkingConfigurationError('Semantic chunking requires an embedding provider.')
    text = document.page_content
    spans = _sentence_spans(text)
    if not spans:
        return []
    sentences = [text[start:end] for start, end in spans]
    vectors = np.asarray(embeddings.embed_documents(sentences), dtype=np.float64)
    if vectors.ndim != 2 or vectors.shape[0] != len(sentences) or not np.isfinite(vectors).all():
        raise ChunkingConfigurationError('Sentence embeddings are invalid.')
    norms = np.linalg.norm(vectors, axis=1)
    if not np.isfinite(norms).all() or np.any(norms == 0):
        raise ChunkingConfigurationError('Sentence embeddings must have nonzero finite norms.')
    vectors = vectors / norms[:, None]
    similarities = np.sum(vectors[:-1] * vectors[1:], axis=1)
    size = configuration['chunk_size']
    units = [
        (position, min(position + size, end), index)
        for index, (start, end) in enumerate(spans)
        for position in range(start, end, size)
    ]
    chunks = []
    chunk_start, chunk_end, previous_sentence = units[0]
    for start, end, sentence in units[1:]:
        boundary = sentence != previous_sentence and similarities[sentence - 1] < configuration['semantic_threshold']
        if boundary or end - chunk_start > size:
            chunks.append(Document(
                page_content=text[chunk_start:chunk_end],
                metadata={**document.metadata, 'start_index': chunk_start},
            ))
            chunk_start = start
        chunk_end = end
        previous_sentence = sentence
    chunks.append(Document(
        page_content=text[chunk_start:chunk_end],
        metadata={**document.metadata, 'start_index': chunk_start},
    ))
    return chunks


def split_documents(documents, strategy, configuration, embeddings=None):
    validate_chunking_configuration(strategy, configuration)
    params = configuration['additional_parameters']
    size = configuration['chunk_size']
    overlap = configuration['chunk_overlap']
    if strategy == 'recursive':
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=size, chunk_overlap=overlap, add_start_index=True,
            separators=params.get('separators', ['\n\n', '\n', ' ', '']),
        )
        chunks = splitter.split_documents(documents)
    elif strategy == 'character':
        splitter = CharacterTextSplitter(
            chunk_size=size, chunk_overlap=overlap, add_start_index=True,
            separator=params.get('separator', '\n\n'),
        )
        chunks = splitter.split_documents(documents)
    elif strategy == 'token':
        splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
            _tokenizer(configuration['tokenizer_name']), chunk_size=size,
            chunk_overlap=overlap, add_start_index=True,
        )
        chunks = splitter.split_documents(documents)
    elif strategy == 'sentence':
        chunks = [
            chunk for document in documents
            for chunk in _sentence_chunks(document, configuration['sentence_group_size'], overlap)
        ]
    elif strategy == 'semantic':
        chunks = [
            chunk for document in documents
            for chunk in _semantic_chunks(document, configuration, embeddings)
        ]
    else:
        chunks = []
        splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[
                ('#', 'h1'), ('##', 'h2'), ('###', 'h3'), ('####', 'h4'),
                ('#####', 'h5'), ('######', 'h6'),
            ],
            strip_headers=False,
        )
        for document in documents:
            if Path(document.metadata.get('source') or '').suffix.lower() not in ('.md', '.markdown'):
                raise ChunkingConfigurationError('Markdown header chunking requires a Markdown document.')
            for chunk in splitter.split_text(document.page_content):
                section = ' / '.join(
                    chunk.metadata.get(key, '') for key in ('h1', 'h2', 'h3', 'h4', 'h5', 'h6')
                    if chunk.metadata.get(key)
                )
                chunk.metadata = {**document.metadata, **chunk.metadata, 'section': section}
                chunks.append(chunk)

    for index, chunk in enumerate(chunks):
        chunk.metadata.setdefault('document_id', None)
        chunk.metadata.setdefault('source', None)
        chunk.metadata.setdefault('page', None)
        chunk.metadata.setdefault('section', None)
        if isinstance(chunk.metadata.get('start_index'), int) and chunk.metadata['start_index'] < 0:
            chunk.metadata.pop('start_index')
        chunk.metadata['chunk_index'] = index
        chunk.metadata['chunking_strategy'] = strategy
        chunk.metadata['content_hash'] = hashlib.sha256(chunk.page_content.encode('utf-8')).hexdigest()
    return chunks
