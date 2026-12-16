from django import forms
from .models import PDFDocument
from .services.provider_registry import EMBEDDING_PROVIDERS, PROVIDERS
from .services.chunking import PDF_STRATEGIES, validate_chunking_configuration
from .services.validators import validate_llm_configuration

class PDFUploadForm(forms.ModelForm):
    class Meta:
        model = PDFDocument
        fields = ['title', 'file']


class LLMConfigurationForm(forms.Form):
    config_id = forms.IntegerField(required=False, min_value=1)
    provider = forms.ChoiceField(choices=[(key, value['label']) for key, value in PROVIDERS.items()])
    model_name = forms.CharField(max_length=255, strip=True)
    api_key = forms.CharField(required=False, strip=True, widget=forms.PasswordInput)
    temperature = forms.FloatField(min_value=0, max_value=1)
    max_output_tokens = forms.IntegerField(min_value=1, max_value=2147483647)
    is_active = forms.BooleanField(required=False)

    def clean(self):
        data = super().clean()
        fields = ('provider', 'model_name', 'temperature', 'max_output_tokens')
        if all(field in data for field in fields):
            try:
                validate_llm_configuration(*(data[field] for field in fields))
            except ValueError as exc:
                raise forms.ValidationError(str(exc)) from exc
        return data


class EmbeddingConfigurationForm(forms.Form):
    config_id = forms.IntegerField(required=False, min_value=1)
    provider = forms.ChoiceField(choices=[(key, value['label']) for key, value in EMBEDDING_PROVIDERS.items()])
    model_name = forms.CharField(max_length=255, strip=True)
    model_revision = forms.CharField(max_length=255, required=False, strip=True)
    device = forms.ChoiceField(choices=[('cpu', 'CPU'), ('cuda', 'CUDA')])
    normalize_embeddings = forms.BooleanField(required=False)
    api_key = forms.CharField(required=False, strip=True, widget=forms.PasswordInput)

    def clean(self):
        data = super().clean()
        if data.get('provider') != 'local' and data.get('model_revision'):
            self.add_error('model_revision', 'Revision is supported only for local models.')
        if data.get('provider') != 'local' and data.get('device') == 'cuda':
            self.add_error('device', 'Device selection applies only to local models.')
        return data


class ChunkingConfigurationForm(forms.Form):
    config_id = forms.IntegerField(required=False, min_value=1)
    strategy = forms.ChoiceField(choices=list(PDF_STRATEGIES.items()))
    chunk_size = forms.IntegerField(min_value=1, max_value=2147483647)
    chunk_overlap = forms.IntegerField(min_value=0, max_value=2147483647)
    tokenizer_name = forms.CharField(max_length=255, required=False, strip=True)
    semantic_threshold = forms.FloatField(min_value=-1, max_value=1)
    sentence_group_size = forms.IntegerField(min_value=1, max_value=2147483647)
    additional_parameters = forms.JSONField(required=False)

    def clean(self):
        data = super().clean()
        if data.get('additional_parameters') is None:
            data['additional_parameters'] = {}
        fields = (
            'strategy', 'chunk_size', 'chunk_overlap', 'tokenizer_name',
            'semantic_threshold', 'sentence_group_size', 'additional_parameters',
        )
        if all(field in data for field in fields):
            try:
                validate_chunking_configuration(data['strategy'], data)
            except ValueError as exc:
                raise forms.ValidationError(str(exc)) from exc
        return data
