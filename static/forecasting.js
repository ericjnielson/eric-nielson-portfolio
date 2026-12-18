(() => {
    const tool = document.querySelector('[data-forecast-tool]');
    const output = document.querySelector('[data-forecast-output]');
    if (!tool || !output) return;

    const tabs = [...tool.querySelectorAll('[data-forecast-tab]')];
    const result = output.querySelector('[data-forecast-result]');
    const status = output.querySelector('[data-forecast-status]');
    const modelName = output.querySelector('[data-forecast-model-name]');
    const bars = output.querySelector('[data-forecast-bars]');
    const metrics = output.querySelector('[data-forecast-metrics]');
    const formula = output.querySelector('[data-forecast-formula-output]');
    if (!tabs.length || !result || !status || !modelName || !bars || !metrics) return;

    const scenarios = ['expected', 'worst', 'best'];
    const models = tabs.map(tab => {
        const panel = document.getElementById(tab.getAttribute('aria-controls'));
        const form = panel?.querySelector('[data-forecast-form]');
        return {
            tab,
            panel,
            form,
            compare: form?.querySelector('[data-forecast-compare]'),
            example: form?.querySelector('[data-forecast-example]'),
            submit: form?.querySelector('button[type=submit]')
        };
    });
    if (models.some(({ form, compare, example, submit }) => !form || !compare || !example || !submit)) return;

    const resultRows = Object.fromEntries(scenarios.map(scenario => [
        scenario,
        {
            value: result.querySelector(`[data-forecast-value="${scenario}"]`),
            bar: result.querySelector(`[data-forecast-bar="${scenario}"]`),
            row: result.querySelector(`[data-forecast-row="${scenario}"]`)
        }
    ]));
    if (Object.values(resultRows).some(({ value, bar }) => !value || !bar) || !resultRows.worst.row || !resultRows.best.row) return;

    const currency = new Intl.NumberFormat('en-US', {
        style: 'currency',
        currency: 'USD',
        maximumFractionDigits: 0
    });
    const decimal = new Intl.NumberFormat('en-US', { maximumFractionDigits: 2 });
    const percent = new Intl.NumberFormat('en-US', {
        style: 'percent',
        maximumFractionDigits: 2
    });

    const customAssumptions = new WeakSet();
    let activeModel;
    let pending;

    function setStatus(message) {
        status.textContent = message;
    }

    function setComparing(form) {
        const comparing = form.querySelector('[data-forecast-compare]').checked;
        form.toggleAttribute('data-forecast-comparing', comparing);
        form.querySelectorAll('[data-forecast-extra]').forEach(group => {
            group.hidden = !comparing;
        });
        form.querySelectorAll('[data-forecast-scenario]').forEach(input => {
            input.disabled = !comparing && input.dataset.forecastScenario !== 'expected';
        });
        return comparing;
    }

    function collectScenarios(form) {
        const values = Object.fromEntries(scenarios.map(scenario => [scenario, {}]));
        for (const input of form.querySelectorAll('input[type=number][data-forecast-key][data-forecast-scenario]')) {
            if (input.disabled || input.value.trim() === '') continue;
            values[input.dataset.forecastScenario][input.dataset.forecastKey] = input.valueAsNumber;
        }
        const { expected, worst, best } = values;
        return { expected, worst: { ...expected, ...worst }, best: { ...expected, ...best } };
    }

    function cancelForecast() {
        if (!pending) return;
        pending.controller.abort();
        pending.button.disabled = false;
        result.removeAttribute('aria-busy');
        pending = undefined;
    }

    function markResultStale(form) {
        cancelForecast();
        if (!form.querySelector('[data-forecast-compare]').checked) {
            for (const scenario of ['worst', 'best']) resultRows[scenario].row.hidden = true;
        }
        setStatus('Run forecast to update the results.');
    }

    function formatMetric(value, format) {
        if (format === 'currency') return currency.format(value);
        if (format === 'percent') return percent.format(value / 100);
        return decimal.format(value);
    }

    function renderMetrics(form, values) {
        const config = form.querySelector('[data-forecast-metric-config]');
        const definitions = config ? JSON.parse(config.textContent) : [];
        const entries = [];
        for (const { key, label, format } of definitions) {
            const number = values?.[key];
            if (!Number.isFinite(number)) continue;

            const group = document.createElement('div');
            const term = document.createElement('dt');
            const description = document.createElement('dd');
            term.textContent = label;
            description.textContent = formatMetric(number, format);
            group.append(term, description);
            entries.push(group);
        }
        metrics.replaceChildren(...entries);
        metrics.hidden = entries.length === 0;
    }

    function renderForecast(data, form, comparing) {
        const values = Object.fromEntries(scenarios.map(scenario => [scenario, data[`${scenario}_case`]]));
        if (!Object.values(values).every(Number.isFinite)) {
            throw new Error('The forecast response is incomplete.');
        }
        const displayed = comparing ? Object.values(values) : [values.expected];
        const min = Math.min(0, ...displayed);
        const max = Math.max(0, ...displayed);
        const position = value => max === min ? 50 : ((value - min) / (max - min)) * 100;
        const zero = position(0);
        bars.toggleAttribute('data-forecast-comparing', comparing);
        bars.style.setProperty('--forecast-zero', `${zero}%`);

        for (const scenario of scenarios) {
            const { value, bar, row } = resultRows[scenario];
            const end = position(values[scenario]);
            if (row) row.hidden = scenario !== 'expected' && !comparing;
            value.textContent = currency.format(values[scenario]);
            bar.style.setProperty('--forecast-start', `${Math.min(end, zero)}%`);
            bar.style.setProperty('--forecast-size', `${Math.abs(end - zero)}%`);
        }

        renderMetrics(form, data.metrics);
        result.hidden = false;
    }

    function revealResult() {
        if (!window.matchMedia('(max-width: 799px)').matches || result.getBoundingClientRect().top < window.innerHeight) return;

        const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
        output.focus({ preventScroll: true });
        output.scrollIntoView({ behavior: reduceMotion ? 'instant' : 'smooth', block: 'start' });
    }

    async function runForecast({ form, compare, submit }, { interactive = false, reveal = false } = {}) {
        cancelForecast();
        if (!(interactive ? form.reportValidity() : form.checkValidity())) {
            setStatus('Check the highlighted assumptions and run the forecast again.');
            return;
        }

        const comparing = compare.checked;
        const request = {
            controller: new AbortController(),
            button: submit
        };
        pending = request;
        request.button.disabled = true;
        result.setAttribute('aria-busy', 'true');
        setStatus('Running forecast…');

        try {
            const response = await fetch(form.action, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ scenarios: collectScenarios(form) }),
                signal: request.controller.signal
            });
            if (!response.ok) throw new Error('Forecast request did not succeed.');
            const data = await response.json();
            if (pending !== request) return;

            renderForecast(data, form, comparing);
            setStatus(customAssumptions.has(form)
                ? 'Forecast updated.'
                : 'Example forecast. Edit the assumptions to model your own feature.');
            if (reveal) revealResult();
        } catch {
            if (pending === request) setStatus('Could not update the forecast. Check your assumptions and try again.');
        } finally {
            if (pending === request) {
                request.button.disabled = false;
                result.removeAttribute('aria-busy');
                pending = undefined;
            }
        }
    }

    function selectModel(model) {
        if (model === activeModel) return;
        activeModel = model;
        models.forEach(({ tab, panel }) => {
            const selected = tab === model.tab;
            tab.setAttribute('aria-selected', String(selected));
            tab.tabIndex = selected ? 0 : -1;
            panel.hidden = !selected;
        });
        modelName.textContent = model.tab.textContent.trim();
        if (formula) formula.textContent = model.form.dataset.forecastFormula || '';
        result.hidden = true;
        runForecast(model);
    }

    for (const model of models) {
        const { form, tab, compare, example, submit } = model;
        example.disabled = false;
        submit.disabled = false;
        setComparing(form);
        tab.addEventListener('click', () => selectModel(model));
        tab.addEventListener('keydown', event => {
            if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;

            const index = models.indexOf(model);
            const destinations = {
                ArrowLeft: (index + models.length - 1) % models.length,
                ArrowRight: (index + 1) % models.length,
                Home: 0,
                End: models.length - 1
            };
            if (!Object.hasOwn(destinations, event.key)) return;

            event.preventDefault();
            const next = models[destinations[event.key]];
            selectModel(next);
            next.tab.focus();
        });

        form.addEventListener('submit', event => {
            event.preventDefault();
            runForecast(model, { interactive: true, reveal: true });
        });
        form.addEventListener('input', event => {
            if (!event.target.matches('input[type=number][data-forecast-key]')) return;

            customAssumptions.add(form);
            markResultStale(form);
        });
        compare.addEventListener('change', () => {
            setComparing(form);
            markResultStale(form);
            runForecast(model);
        });
        example.addEventListener('click', () => {
            const comparing = compare.checked;
            form.reset();
            compare.checked = comparing;
            customAssumptions.delete(form);
            setComparing(form);
            runForecast(model, { interactive: true });
        });
    }

    selectModel(models.find(({ tab }) => tab.getAttribute('aria-selected') === 'true') || models[0]);
})();
