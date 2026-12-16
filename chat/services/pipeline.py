from langchain_community.vectorstores import FAISS

from .embedding_factory import EmbeddingConfigurationError, get_embeddings
from .generation import generate_answer
from .ingestion import process_pdf


def get_answer(
    query, vector_store_path, model_name="models/gemini-1.5-flash",
    gemini_key=None, openai_key=None, llm=None, embeddings=None,
):
    if embeddings is None:
        embeddings = get_embeddings(gemini_key=gemini_key, openai_key=openai_key)
    vectorstore = FAISS.load_local(
        vector_store_path, embeddings, allow_dangerous_deserialization=True
    )
    if hasattr(embeddings, 'dimension') and vectorstore.index.d != embeddings.dimension:
        raise EmbeddingConfigurationError('FAISS index dimension does not match the embedding provider.')
    kwargs = {'gemini_key': gemini_key, 'openai_key': openai_key}
    if llm is not None:
        kwargs['llm'] = llm
    return generate_answer(query, vectorstore, model_name, **kwargs)
