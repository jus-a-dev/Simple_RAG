(() => {
    const registry = JSON.parse(document.getElementById('embedding-provider-registry').textContent);
    const form = document.getElementById('embedding-settings-form');
    const editor = document.getElementById('embedding-config-editor');
    const provider = document.getElementById('embedding-provider');
    const model = document.getElementById('embedding-model');
    const customModel = document.getElementById('embedding-custom-model');
    const revision = document.getElementById('embedding-revision');
    const device = document.getElementById('embedding-device');
    const apiKey = document.getElementById('embedding-api-key');
    const message = document.getElementById('embedding-settings-message');
    const dimension = document.getElementById('embedding-dimension');
    const clearButton = document.getElementById('embedding-clear');
    const uploadSelector = document.getElementById('upload-embedding-selector');

    function updateUpload() {
        document.getElementById('upload-btn').disabled =
            uploadSelector.dataset.legacyEnabled !== 'true' && !uploadSelector.value;
    }

    function updateModelHint() {
        const selected = registry[provider.value].models.find(item => item.name === customModel.value);
        document.getElementById('embedding-model-hint').textContent = selected ? selected.hint : 'Custom model';
    }

    function populateModels(selected) {
        model.replaceChildren();
        for (const item of registry[provider.value].models) model.add(new Option(item.name, item.name));
        model.add(new Option('Custom model', ''));
        model.value = registry[provider.value].models.some(item => item.name === selected) ? selected : '';
        if (!selected) model.selectedIndex = 0;
        customModel.value = selected || model.value;
        updateModelHint();
    }

    function updateProvider() {
        const local = provider.value === 'local';
        document.getElementById('embedding-local-settings').hidden = !local;
        document.getElementById('embedding-key-settings').hidden = local;
        if (!local) {
            revision.value = '';
            device.value = 'cpu';
        } else {
            apiKey.value = '';
        }
        clearButton.disabled = !editor.value || local;
    }

    provider.addEventListener('change', () => {
        populateModels('');
        updateProvider();
        dimension.textContent = 'Dimensions: not measured';
    });
    model.addEventListener('change', () => {
        customModel.value = model.value;
        updateModelHint();
        dimension.textContent = 'Dimensions: not measured';
        if (!model.value) customModel.focus();
    });
    customModel.addEventListener('input', () => {
        updateModelHint();
        dimension.textContent = 'Dimensions: not measured';
    });
    editor.addEventListener('change', () => {
        const selected = editor.selectedOptions[0];
        document.getElementById('embedding-config-id').value = editor.value;
        provider.value = selected.dataset.provider || Object.keys(registry)[0];
        populateModels(selected.dataset.model || '');
        revision.value = selected.dataset.revision || '';
        device.value = selected.dataset.device || 'cpu';
        document.getElementById('embedding-normalize').checked = selected.dataset.normalize === 'true';
        dimension.textContent = selected.dataset.dimension ? `Dimensions: ${selected.dataset.dimension}` : 'Dimensions: not measured';
        apiKey.value = '';
        message.textContent = '';
        updateProvider();
    });

    async function send(url, data) {
        const response = await fetch(url, {
            method: 'POST',
            headers: {'X-CSRFToken': form.elements.csrfmiddlewaretoken.value},
            body: data,
        });
        const result = await response.json();
        if (!response.ok || !result.success) throw new Error(result.error || 'Request failed.');
        return result;
    }

    async function submit(url, reload) {
        if (!form.reportValidity()) return;
        message.textContent = 'Working...';
        try {
            const result = await send(url, new FormData(form));
            if (reload) location.reload();
            else {
                dimension.textContent = `Dimensions: ${result.dimension}`;
                message.textContent = 'Embedding generated successfully.';
            }
        } catch (error) {
            message.textContent = error.message || 'Request failed.';
        }
    }
    form.addEventListener('submit', event => {
        event.preventDefault();
        submit(form.dataset.saveUrl, true);
    });
    document.getElementById('embedding-test').addEventListener('click', () => submit(form.dataset.testUrl, false));
    clearButton.addEventListener('click', async () => {
        if (!confirm('Clear the saved embedding API key?')) return;
        try {
            await send(editor.selectedOptions[0].dataset.clearUrl, new FormData());
            location.reload();
        } catch (error) {
            message.textContent = error.message || 'Request failed.';
        }
    });
    uploadSelector.addEventListener('change', updateUpload);
    populateModels('');
    updateProvider();
    updateUpload();
})();
