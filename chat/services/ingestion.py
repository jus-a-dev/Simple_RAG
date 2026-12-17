from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from .chunking import DEFAULT_CHUNKING, effective_chunking_configuration, split_documents
from .embedding_factory import get_embeddings
from .index_metadata import write_chunking_metadata


def load_pdf(file_path, document_id=None, source=None):
    documents = PyPDFLoader(file_path).load()
    for document in documents:
        document.metadata['document_id'] = document_id
        if source is not None:
            document.metadata['source'] = source
    return documents


def process_pdf(file_path, vector_store_path, gemini_key=None, openai_key=None, embeddings=None,
                chunking=None, document_id=None):
    documents = load_pdf(file_path, document_id=document_id)
    chunking = chunking or DEFAULT_CHUNKING
    if embeddings is None:
        embeddings = get_embeddings(gemini_key=gemini_key, openai_key=openai_key)
    splits = split_documents(documents, chunking['strategy'], chunking, embeddings=embeddings)
    vectorstore = FAISS.from_documents(documents=splits, embedding=embeddings)
    vectorstore.save_local(vector_store_path)
    write_chunking_metadata(vector_store_path, effective_chunking_configuration(chunking))
    return vectorstore
