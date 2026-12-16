import json
import os
import tempfile


class EmbeddingCompatibilityError(ValueError):
    pass


def embedding_identity(configuration, dimension):
    return {
        'provider': configuration['provider'],
        'model_name': configuration['model_name'],
        'model_revision': configuration['model_revision'],
        'normalize_embeddings': configuration['normalize_embeddings'],
        'dimension': dimension,
    }


def _write_metadata(path, filename, data):
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path, delete=False) as file:
            temporary_path = file.name
            json.dump(data, file, sort_keys=True)
        os.replace(temporary_path, os.path.join(path, filename))
    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.remove(temporary_path)


def write_embedding_metadata(path, configuration, dimension):
    _write_metadata(path, 'embedding.json', embedding_identity(configuration, dimension))


def write_chunking_metadata(path, configuration):
    _write_metadata(path, 'chunking.json', configuration)


def validate_embedding_index(path, configuration, dimension):
    try:
        with open(os.path.join(path, 'embedding.json'), encoding='utf-8') as file:
            saved = json.load(file)
    except (OSError, ValueError) as exc:
        raise EmbeddingCompatibilityError('Embedding metadata is missing or invalid; reindex the document.') from exc
    if saved != embedding_identity(configuration, dimension):
        raise EmbeddingCompatibilityError('Embedding settings do not match this index; reindex the document.')
