import hashlib
import secrets

from cryptography.fernet import Fernet, InvalidToken
from django.conf import settings
from django.db import transaction
from django.utils import timezone

from chat.models import ChunkingConfig, EmbeddingConfig, LLMProviderConfig


SESSION_OWNER_KEY = 'rag_config_owner'


class CredentialConfigurationError(ValueError):
    pass


def _cipher():
    key = settings.RAG_CREDENTIAL_ENCRYPTION_KEY
    if not key:
        raise CredentialConfigurationError('Credential encryption is not configured.')
    try:
        return Fernet(key.encode('ascii') if isinstance(key, str) else key)
    except (ValueError, TypeError, UnicodeEncodeError) as exc:
        raise CredentialConfigurationError('Credential encryption key is invalid.') from exc


def encrypt_credential(value):
    return _cipher().encrypt(value.encode('utf-8')).decode('ascii')


def decrypt_credential(value):
    if not value:
        raise CredentialConfigurationError('This configuration has no API key.')
    try:
        return _cipher().decrypt(value.encode('ascii')).decode('utf-8')
    except (InvalidToken, UnicodeError) as exc:
        raise CredentialConfigurationError('Could not decrypt the saved API key.') from exc


def _owner_hash(token):
    return hashlib.sha256(token.encode('utf-8')).hexdigest()


def owner_values(request):
    if request.user.is_authenticated:
        return {'user': request.user, 'session_owner_hash': '', 'session_expires_at': None}
    token = request.session.get(SESSION_OWNER_KEY)
    if not token:
        token = secrets.token_urlsafe(32)
        request.session[SESSION_OWNER_KEY] = token
    request.session.modified = True
    return {
        'user': None,
        'session_owner_hash': _owner_hash(token),
        'session_expires_at': request.session.get_expiry_date(),
    }


def _owned_configs(request, model):
    if request.user.is_authenticated:
        return model.objects.filter(user=request.user)
    token = request.session.get(SESSION_OWNER_KEY)
    if not token:
        return model.objects.none()
    configs = model.objects.filter(
        user__isnull=True, session_owner_hash=_owner_hash(token),
        session_expires_at__gt=timezone.now(),
    )
    request.session.modified = True
    configs.update(session_expires_at=request.session.get_expiry_date())
    return configs


def owned_llm_configs(request):
    return _owned_configs(request, LLMProviderConfig)


def owned_embedding_configs(request):
    return _owned_configs(request, EmbeddingConfig)


def owned_chunking_configs(request):
    return _owned_configs(request, ChunkingConfig)


@transaction.atomic
def transfer_session_configs(token, user):
    if token:
        for model in (LLMProviderConfig, EmbeddingConfig, ChunkingConfig):
            model.objects.filter(
                user__isnull=True, session_owner_hash=_owner_hash(token),
                session_expires_at__gt=timezone.now(),
            ).update(user=user, session_owner_hash='', session_expires_at=None)


def delete_session_configs(request):
    token = request.session.pop(SESSION_OWNER_KEY, None)
    if token:
        for model in (LLMProviderConfig, EmbeddingConfig, ChunkingConfig):
            model.objects.filter(
                user__isnull=True, session_owner_hash=_owner_hash(token),
            ).delete()
