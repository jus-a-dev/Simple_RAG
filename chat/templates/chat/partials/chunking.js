(() => {
    const configs = JSON.parse(document.getElementById('chunking-config-data').textContent);
    const form = document.getElementById('chunking-settings-form');
    const editor = document.getElementById('chunking-config-editor');
    const strategy = document.getElementById('chunking-strategy');
    const size = document.getElementById('chunk-size');
    const overlap = document.getElementById('chunk-overlap');
    const tokenizer = document.getElementById('chunk-tokenizer');
    const threshold = document.getElementById('chunk-threshold');
    const group = document.getElementById('chunk-sentence-group');
    const parameters = document.getElementById('chunk-parameters');
    const message = document.getElementById('chunking-settings-message');

    function showFields() {
        const selected = strategy.value;
        document.getElementById('chunk-size-settings').hidden = selected === 'sentence';
        document.getElementById('chunk-overlap-settings').hidden = selected === 'semantic';
        document.getElementById('chunk-tokenizer-settings').hidden = selected !== 'token';
        document.getElementById('chunk-sentence-settings').hidden = selected !== 'sentence';
        document.getElementById('chunk-semantic-settings').hidden = selected !== 'semantic';
        document.getElementById('chunk-parameters-settings').hidden = !['recursive', 'character'].includes(selected);
        document.getElementById('chunk-parameters-hint').textContent = selected === 'character'
            ? 'Example: {"separator":"\\n\\n"}'
            : 'Example: {"separators":["\\n\\n","\\n"," ",""]}';
    }

    strategy.addEventListener('change', () => {
        overlap.value = strategy.value === 'semantic' ? '0' : strategy.value === 'sentence' ? '1' : '200';
        parameters.value = '{}';
        showFields();
    });
    editor.addEventListener('change', () => {
        const config = configs.find(item => String(item.id) === editor.value);
        document.getElementById('chunking-config-id').value = editor.value;
        strategy.value = config ? config.strategy : 'recursive';
        size.value = config ? config.chunk_size : 1000;
        overlap.value = config ? config.chunk_overlap : 200;
        tokenizer.value = config ? config.tokenizer_name : '';
        threshold.value = config ? config.semantic_threshold : 0.5;
        group.value = config ? config.sentence_group_size : 3;
        parameters.value = JSON.stringify(config ? config.additional_parameters : {});
        message.textContent = '';
        showFields();
    });
    form.addEventListener('submit', async event => {
        event.preventDefault();
        if (!form.reportValidity()) return;
        message.textContent = 'Saving...';
        try {
            const response = await fetch(form.dataset.saveUrl, {
                method: 'POST',
                headers: {'X-CSRFToken': form.elements.csrfmiddlewaretoken.value},
                body: new FormData(form),
            });
            const result = await response.json();
            if (!response.ok || !result.success) {
                const details = result.fields ? Object.values(result.fields).flat().join(' ') : '';
                throw new Error(details || result.error || 'Unable to save settings.');
            }
            location.reload();
        } catch (error) {
            message.textContent = error.message || 'Unable to save settings.';
        }
    });

    const upload = document.getElementById('pdf-upload-form');
    const preview = document.getElementById('chunk-preview');
    const summary = document.getElementById('chunk-preview-summary');
    const samples = document.getElementById('chunk-preview-samples');
    document.getElementById('preview-chunks-btn').addEventListener('click', async () => {
        preview.hidden = false;
        samples.replaceChildren();
        summary.textContent = 'Previewing...';
        const chunkConfig = configs.find(item => String(item.id) === document.getElementById('upload-chunking-selector').value);
        if (chunkConfig && chunkConfig.strategy === 'semantic') {
            summary.textContent = 'Embedding all sentences for semantic preview...';
        }
        try {
            const response = await fetch(upload.dataset.previewUrl, {
                method: 'POST',
                headers: {'X-CSRFToken': upload.elements.csrfmiddlewaretoken.value},
                body: new FormData(upload),
            });
            const result = await response.json();
            if (!response.ok || !result.success) throw new Error(result.error || 'Preview failed.');
            const embedding = document.getElementById('upload-embedding-selector').selectedOptions[0].textContent;
            const chunking = document.getElementById('upload-chunking-selector').selectedOptions[0].textContent;
            const settings = {};
            if (!chunkConfig) {
                settings.size = 1000;
                settings.overlap = 200;
            } else {
                if (chunkConfig.strategy !== 'sentence') settings.size = chunkConfig.chunk_size;
                if (chunkConfig.strategy !== 'semantic') settings.overlap = chunkConfig.chunk_overlap;
                if (chunkConfig.strategy === 'token') settings.tokenizer = chunkConfig.tokenizer_name;
                if (chunkConfig.strategy === 'sentence') settings.sentence_group_size = chunkConfig.sentence_group_size;
                if (chunkConfig.strategy === 'semantic') settings.threshold = chunkConfig.semantic_threshold;
                if (['recursive', 'character'].includes(chunkConfig.strategy)) settings.parameters = chunkConfig.additional_parameters;
            }
            summary.textContent = `${embedding}; ${chunking}; ${JSON.stringify(settings)}. ${result.total_chunks} chunks; average ${result.average_size.toFixed(1)} characters; maximum ${result.max_size} characters.`;
            for (const [index, item] of result.previews.entries()) {
                const sample = document.createElement('div');
                sample.className = 'mt-2 p-2 bg-white bg-opacity-10 rounded';
                sample.textContent = `Chunk ${index + 1}: ${item.text}`;
                samples.appendChild(sample);
            }
        } catch (error) {
            summary.textContent = error.message || 'Preview failed.';
        }
    });
    showFields();
})();
