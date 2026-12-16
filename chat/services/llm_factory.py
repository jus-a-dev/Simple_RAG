from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI

from .validators import validate_llm_configuration


def get_llm(provider, model_name, api_key, configuration):
    validate_llm_configuration(
        provider, model_name, configuration['temperature'], configuration['max_output_tokens']
    )
    if not api_key or not api_key.strip():
        raise ValueError('API key is required.')

    options = {
        'model': model_name.strip(),
        'temperature': configuration['temperature'],
        'max_tokens': configuration['max_output_tokens'],
    }
    if provider == 'gemini':
        return ChatGoogleGenerativeAI(google_api_key=api_key, **options)
    if provider == 'openai':
        return ChatOpenAI(openai_api_key=api_key, **options)
    if provider == 'anthropic':
        return ChatAnthropic(anthropic_api_key=api_key, **options)
    return ChatGroq(groq_api_key=api_key, **options)
