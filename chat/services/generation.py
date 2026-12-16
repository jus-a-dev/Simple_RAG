import logging

from django.conf import settings
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

logger = logging.getLogger(__name__)


def generate_answer(query, vectorstore, model_name, gemini_key=None, openai_key=None, llm=None):
    if llm is None:
        if openai_key and model_name.startswith('gpt'):
            llm = ChatOpenAI(model=model_name, temperature=0.3, openai_api_key=openai_key)
        else:
            api_key = gemini_key or getattr(settings, 'GOOGLE_API_KEY', None)
            if model_name.startswith('gpt'):
                model_name = "models/gemini-1.5-flash"
            llm = ChatGoogleGenerativeAI(
                model=model_name, temperature=0.3, google_api_key=api_key
            )

    system_prompt = (
        "You are an assistant for question-answering tasks. "
        "Use the following pieces of retrieved context to answer "
        "the question. If you don't know the answer, say that you "
        "don't know. Use three sentences maximum and keep the "
        "answer concise."
        "\n\n"
        "{context}"
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            ("human", "{input}"),
        ]
    )
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(vectorstore.as_retriever(), question_answer_chain)

    try:
        response = rag_chain.invoke({"input": query})
        return response["answer"]
    except Exception as e:
        logger.error("Chain error (%s)", type(e).__name__)
        raise
