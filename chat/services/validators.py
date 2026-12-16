from .provider_registry import PROVIDERS


def validate_llm_configuration(provider, model_name, temperature, max_output_tokens):
    if provider not in PROVIDERS:
        raise ValueError('Unknown LLM provider.')
    if not model_name or not model_name.strip():
        raise ValueError('Model name is required.')
    if not 0 <= temperature <= 1:
        raise ValueError('Temperature must be between 0 and 1.')
    if max_output_tokens < 1:
        raise ValueError('Maximum output tokens must be positive.')
