from functools import lru_cache

import numpy as np
from django.conf import settings
from langchain_core.embeddings import Embeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_openai import OpenAIEmbeddings

from .provider_registry import EMBEDDING_PROVIDERS


_BGE_QUERY_INSTRUCTION = 'Represent this sentence for searching relevant passages: '
_BGE_INSTRUCTED_MODELS = {
    'BAAI/bge-small-en-v1.5', 'BAAI/bge-base-en-v1.5', 'BAAI/bge-large-en-v1.5',
}


class EmbeddingConfigurationError(ValueError):
    pass


def validate_embedding_configuration(configuration):
    if configuration['provider'] not in EMBEDDING_PROVIDERS:
        raise EmbeddingConfigurationError('Unknown embedding provider.')
    if not configuration['model_name'].strip():
        raise EmbeddingConfigurationError('Embedding model is required.')
    if configuration['device'] not in ('cpu', 'cuda'):
        raise EmbeddingConfigurationError('Unsupported embedding device.')
    if configuration['provider'] != 'local' and (
        configuration['device'] != 'cpu' or configuration['model_revision']
    ):
        raise EmbeddingConfigurationError('Device and revision apply only to local embedding models.')


@lru_cache(maxsize=4)
def _load_local_model(model_name, revision, device):
    import torch
    from sentence_transformers import SentenceTransformer

    if device == 'cuda' and not torch.cuda.is_available():
        raise EmbeddingConfigurationError('CUDA is not available on this server.')
    return SentenceTransformer(model_name, revision=revision or None, device=device)


class SentenceTransformerEmbeddings(Embeddings):
    def __init__(self, model_name, revision, device):
        self.model_name = model_name
        self.model = _load_local_model(model_name, revision, device)

    def embed_documents(self, texts):
        return self.model.encode(
            texts, batch_size=32, convert_to_numpy=True, normalize_embeddings=False,
        ).tolist()

    def embed_query(self, text):
        if self.model_name in _BGE_INSTRUCTED_MODELS:
            text = _BGE_QUERY_INSTRUCTION + text
        return self.model.encode(
            [text], batch_size=32, convert_to_numpy=True, normalize_embeddings=False,
        )[0].tolist()


class CheckedEmbeddings(Embeddings):
    def __init__(self, provider, dimension, normalize):
        self.provider = provider
        self.dimension = dimension
        self.normalize = normalize

    def _checked(self, vectors):
        result = []
        for vector in vectors:
            values = np.asarray(vector, dtype=np.float64)
            if values.ndim != 1 or len(values) != self.dimension or not np.isfinite(values).all():
                raise EmbeddingConfigurationError('Embedding vector has an invalid dimension or non-finite values.')
            if self.normalize:
                norm = np.linalg.norm(values)
                if not np.isfinite(norm) or not norm:
                    raise EmbeddingConfigurationError('Cannot normalize an invalid or zero embedding vector.')
                values = values / norm
            result.append(values.tolist())
        return result

    def embed_documents(self, texts):
        vectors = self.provider.embed_documents(texts)
        if len(vectors) != len(texts):
            raise EmbeddingConfigurationError('Embedding provider returned the wrong number of vectors.')
        return self._checked(vectors)

    def embed_query(self, text):
        return self._checked([self.provider.embed_query(text)])[0]


def get_embedding_dimension(provider):
    if isinstance(provider, SentenceTransformerEmbeddings):
        get_dimension = getattr(provider.model, 'get_embedding_dimension', None)
        if get_dimension is None:
            get_dimension = provider.model.get_sentence_embedding_dimension
        dimension = get_dimension()
    else:
        dimension = len(provider.embed_query('dimension probe'))
    if not isinstance(dimension, int) or dimension < 1:
        raise EmbeddingConfigurationError('Could not determine embedding dimensions.')
    return dimension


def get_embedding_provider(configuration, api_key=None):
    validate_embedding_configuration(configuration)
    provider = configuration['provider']
    model = configuration['model_name']
    if provider == 'local':
        embeddings = SentenceTransformerEmbeddings(
            model, configuration['model_revision'], configuration['device']
        )
    else:
        if not api_key or not api_key.strip():
            raise EmbeddingConfigurationError('Embedding API key is required.')
        if provider == 'gemini':
            embeddings = GoogleGenerativeAIEmbeddings(model=model, google_api_key=api_key)
        else:
            embeddings = OpenAIEmbeddings(model=model, openai_api_key=api_key)
    dimension = get_embedding_dimension(embeddings)
    expected = configuration.get('dimensions')
    if expected is not None and dimension != expected:
        raise EmbeddingConfigurationError('Embedding dimension differs from the saved configuration.')
    return CheckedEmbeddings(embeddings, dimension, configuration['normalize_embeddings'])


def get_embeddings(gemini_key=None, openai_key=None):
    """Choose embeddings using the existing OpenAI-first key precedence."""
    if openai_key:
        return OpenAIEmbeddings(openai_api_key=openai_key)

    api_key = gemini_key or getattr(settings, 'GOOGLE_API_KEY', None)
    return GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001", google_api_key=api_key
    )
