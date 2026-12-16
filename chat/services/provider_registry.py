PROVIDERS = {
    'gemini': {'label': 'Google Gemini', 'models': ['gemini-2.5-flash', 'gemini-2.5-pro']},
    'openai': {'label': 'OpenAI', 'models': ['gpt-4o', 'gpt-4o-mini']},
    'anthropic': {'label': 'Anthropic', 'models': ['claude-sonnet-4-5', 'claude-haiku-4-5']},
    'groq': {'label': 'Groq', 'models': ['llama-3.3-70b-versatile', 'openai/gpt-oss-20b']},
}

EMBEDDING_PROVIDERS = {
    'local': {
        'label': 'Sentence Transformers',
        'models': [
            {'name': 'BAAI/bge-small-en-v1.5', 'hint': 'English, nominally 384 dimensions'},
            {'name': 'BAAI/bge-base-en-v1.5', 'hint': 'English, nominally 768 dimensions'},
            {'name': 'BAAI/bge-large-en-v1.5', 'hint': 'English, nominally 1024 dimensions'},
            {'name': 'BAAI/bge-m3', 'hint': 'Multilingual, nominally 1024 dimensions'},
            {'name': 'sentence-transformers/all-MiniLM-L6-v2', 'hint': 'Lightweight, nominally 384 dimensions'},
        ],
    },
    'gemini': {'label': 'Google Gemini', 'models': [
        {'name': 'models/gemini-embedding-001', 'hint': 'Hosted; dimensions measured at runtime'},
    ]},
    'openai': {'label': 'OpenAI', 'models': [
        {'name': 'text-embedding-3-small', 'hint': 'Hosted; dimensions measured at runtime'},
        {'name': 'text-embedding-3-large', 'hint': 'Hosted; dimensions measured at runtime'},
    ]},
}
