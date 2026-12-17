(() => {
    const registry = JSON.parse(document.getElementById('llm-provider-registry').textContent);
    const form = document.getElementById('llm-settings-form');
    const editor = document.getElementById('llm-config-editor');
    const provider = document.getElementById('llm-provider');
    const model = document.getElementById('llm-model');
    const customModel = document.getElementById('llm-custom-model');
    const message = document.getElementById('llm-settings-message');
    const clearButton = document.getElementById('llm-clear');

    function populateModels(selected) {
        model.replaceChildren();
        for (const name of registry[provider.value].models) {
            model.add(new Option(name, name));
        }
        model.add(new Option('Custom model', ''));
        model.value = registry[provider.value].models.includes(selected) ? selected : '';
        if (!selected) model.selectedIndex = 0;
        customModel.value = selected || model.value;
    }

    provider.addEventListener('change', () => populateModels(''));
    model.addEventListener('change', () => {
        customModel.value = model.value;
        if (!model.value) customModel.focus();
    });
    editor.addEventListener('change', () => {
        const selected = editor.selectedOptions[0];
        document.getElementById('llm-config-id').value = editor.value;
        provider.value = selected.dataset.provider || Object.keys(registry)[0];
        populateModels(selected.dataset.model || '');
        document.getElementById('llm-temperature').value = selected.dataset.temperature || '0.3';
        document.getElementById('llm-max-tokens').value = selected.dataset.maxTokens || '1024';
        document.getElementById('llm-active').checked = selected.dataset.active !== 'false';
        document.getElementById('llm-api-key').value = '';
        clearButton.disabled = !editor.value;
        message.textContent = '';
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
            else message.textContent = result.message;
        } catch (error) {
            message.textContent = error.message || 'Request failed.';
        }
    }

    form.addEventListener('submit', event => {
        event.preventDefault();
        submit(form.dataset.saveUrl, true);
    });
    document.getElementById('llm-test').addEventListener('click', () => submit(form.dataset.testUrl, false));
    clearButton.addEventListener('click', async () => {
        if (!confirm('Clear the saved API key for this configuration?')) return;
        try {
            await send(editor.selectedOptions[0].dataset.clearUrl, new FormData());
            location.reload();
        } catch (error) {
            message.textContent = error.message || 'Request failed.';
        }
    });
    populateModels('');
})();
