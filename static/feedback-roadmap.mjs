const MAX_NOTES = 16;
const MODEL = 'gemini-decision-2';
const percent = new Intl.NumberFormat('en-US', { style: 'percent', maximumFractionDigits: 1 });
const noteCount = (count) => count === 1 ? '1 note' : `${count} notes`;
const certainty = (probabilityYes) => Math.max(probabilityYes, 1 - probabilityYes);

export function feedbackDisposition(result, override, threshold) {
  if (!result) return { status: 'draft' };

  const decision = override ?? {
    theme: result.theme.choice,
    blocker: result.blocker >= .5,
    commitment: result.commitment >= .5,
  };
  if (override) return { ...decision, status: 'confirmed', include: decision.theme !== 'other' };

  const signals = [
    ['the underlying problem', result.theme.confidence],
    ['whether the workflow is blocked', certainty(result.blocker)],
    ['whether the customer made a paid commitment', certainty(result.commitment)],
  ];
  const uncertain = signals.filter(([, probability]) => probability < threshold).map(([label]) => label);
  const include = decision.theme !== 'other' && !uncertain.length;
  return { ...decision, status: include ? 'included' : 'review', include, uncertain };
}

export function feedbackRoadmap(dispositions) {
  const counts = new Map();
  for (const item of dispositions) {
    if (!item.include) continue;
    const theme = counts.get(item.theme) ?? { theme: item.theme, total: 0, blockers: 0, commitments: 0 };
    theme.total += 1;
    theme.blockers += Number(item.blocker);
    theme.commitments += Number(item.commitment);
    counts.set(item.theme, theme);
  }
  return [...counts.values()].sort((a, b) =>
    b.blockers - a.blockers || b.commitments - a.commitments || b.total - a.total || a.theme.localeCompare(b.theme));
}

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function isProbability(value) {
  return Number.isFinite(value) && value >= 0 && value <= 1;
}

function validAnswer(answer, index, themes) {
  const theme = answer?.theme;
  return answer?.index === index && Boolean(theme) && Object.hasOwn(themes, theme.choice)
    && isProbability(theme.confidence) && Boolean(theme.probabilities)
    && Object.keys(themes).every((key) => isProbability(theme.probabilities[key]))
    && isProbability(answer.blocker) && isProbability(answer.commitment);
}

function validEvaluation(data, length, themes) {
  return data?.model === MODEL && Array.isArray(data.items) && data.items.length === length
    && data.items.every((answer, index) => validAnswer(answer, index, themes));
}

const form = typeof document === 'undefined' ? null : document.querySelector('#feedback-form');
if (form) {
  const get = (id) => document.getElementById(`feedback-${id}`);
  const { example, sources, themes, recorded } = JSON.parse(get('data').textContent);
  const inbox = get('list');
  const sourceInput = get('note-source');
  const textInput = get('note-text');
  const runButton = get('run');
  const addButton = get('new');
  const removeButton = get('remove');
  const status = get('status');
  const thresholdInput = get('threshold');
  const noteReview = get('inspector');
  const reviewTheme = get('review-theme');
  const reviewBlocker = get('review-blocker');
  const reviewCommitment = get('review-commitment');
  const resetReview = get('reset-review');
  const apiKey = get('key');
  const keyDetails = get('key-details');
  const live = form.dataset.livePreview === 'true';
  const hasRecording = validEvaluation(recorded, example.length, themes);
  const titles = { draft: 'Draft', review: 'Review', included: 'Included', confirmed: 'Confirmed' };

  let notes = [];
  let selected = 0;
  let evaluation = null;
  let pending = null;
  const overrides = new Map();

  function threshold() {
    return thresholdInput.valueAsNumber / 100;
  }

  function decisions() {
    return notes.map((_, index) => feedbackDisposition(evaluation?.items[index], overrides.get(index), threshold()));
  }

  function setStatus(message, state = 'idle') {
    status.textContent = message;
    status.dataset.state = state;
  }

  function renderInbox(itemDecisions = decisions()) {
    const rows = notes.map((note, index) => {
      const decision = itemDecisions[index];
      const row = element('li', 'feedback-inbox-item');
      const button = element('button', 'feedback-note-button');
      button.type = 'button';
      button.dataset.status = decision.status;
      button.setAttribute('aria-pressed', String(index === selected));
      const heading = element('span', 'feedback-note-heading');
      heading.append(
        element('span', 'feedback-note-source', sources[note.source]),
      );
      if (live || evaluation) heading.append(element('span', 'feedback-note-state', titles[decision.status]));
      button.append(heading, element('span', 'feedback-note-excerpt', note.text.trim() || 'New feedback note'));
      button.addEventListener('click', () => {
        selected = index;
        renderEditor();
        renderInbox(itemDecisions);
        renderInspector(itemDecisions[selected]);
        inbox.children[selected].firstElementChild.focus({ preventScroll: true });
      });
      row.append(button);
      return row;
    });
    inbox.replaceChildren(...rows);
    get('count').textContent = noteCount(notes.length);
    if (addButton) addButton.disabled = notes.length >= MAX_NOTES;
  }

  function renderEditor() {
    const note = notes[selected];
    if (live) {
      sourceInput.value = note.source;
      textInput.value = note.text;
      removeButton.disabled = notes.length === 1;
    } else {
      sourceInput.textContent = sources[note.source];
      textInput.textContent = note.text;
    }
  }

  function renderChart(itemDecisions) {
    const included = itemDecisions.filter((item) => item.include).length;
    const reviewing = itemDecisions.filter((item) => item.status === 'review').length;
    const unassigned = itemDecisions.length - included - reviewing;
    const messages = [`${included} on the roadmap`, `${reviewing} in review`];
    if (unassigned) messages.push(`${unassigned} outside the tracked themes`);
    get('summary').textContent = messages.join(' · ');

    const ranked = feedbackRoadmap(itemDecisions);
    if (!ranked.length) {
      get('chart').replaceChildren(element('li', 'feedback-chart-empty', 'Confirm a note in a tracked theme or adjust the confidence threshold to include evidence.'));
      return;
    }

    const maxTotal = Math.max(...ranked.map((item) => item.total));
    const rows = ranked.map((item) => {
      const row = element('li', 'feedback-chart-row');
      const heading = element('div', 'feedback-chart-heading');
      heading.append(
        element('strong', 'feedback-chart-name', themes[item.theme]),
        element('span', 'feedback-chart-total', noteCount(item.total)),
      );

      const track = element('div', 'feedback-chart-track');
      track.setAttribute('aria-hidden', 'true');
      const fill = element('span', 'feedback-chart-fill');
      fill.style.width = percent.format(item.total / maxTotal);
      track.append(fill);

      const metrics = element('div', 'feedback-chart-metrics');
      metrics.append(
        element('span', 'feedback-chart-blockers', item.blockers === 1 ? '1 blocker' : `${item.blockers} blockers`),
        element('span', 'feedback-chart-commitments', item.commitments === 1 ? '1 paid commitment' : `${item.commitments} paid commitments`),
      );
      row.append(heading, track, metrics);
      return row;
    });
    get('chart').replaceChildren(...rows);
  }

  function reviewMessage(decision) {
    if (decision.status === 'confirmed') {
      return decision.include
        ? `The reviewer confirmed this note for ${themes[decision.theme]}. The bars show the original model response.`
        : 'The reviewer assigned this note to Other. It stays outside the roadmap.';
    }
    if (decision.theme === 'other') return 'The model assigned this note to Other. Review which tracked problem, if any, it supports.';
    if (decision.uncertain.length) {
      const checks = new Intl.ListFormat('en-US').format(decision.uncertain);
      return `Review needed because model confidence fell below ${percent.format(threshold())} for ${checks}.`;
    }
    return `Included because the theme and both checks meet the ${percent.format(threshold())} confidence threshold.`;
  }

  function renderInspector(decision) {
    noteReview.hidden = !evaluation;
    if (!evaluation) return;

    const answer = evaluation.items[selected];
    get('review-reason').textContent = reviewMessage(decision);
    get('blocker-probability').textContent = percent.format(answer.blocker);
    get('commitment-probability').textContent = percent.format(answer.commitment);

    const themeRows = Object.entries(themes)
      .sort(([keyA], [keyB]) => answer.theme.probabilities[keyB] - answer.theme.probabilities[keyA])
      .map(([key, label]) => {
        const row = element('li', 'feedback-probability-row');
        row.dataset.chosen = String(key === answer.theme.choice);
        const probability = answer.theme.probabilities[key];
        const meter = element('meter', 'feedback-probability-meter');
        meter.max = 1;
        meter.value = probability;
        meter.setAttribute('aria-hidden', 'true');
        row.append(
          element('span', 'feedback-probability-name', label),
          meter,
          element('span', 'feedback-probability-value', percent.format(probability)),
        );
        return row;
      });
    get('theme-probabilities').replaceChildren(...themeRows);
    reviewTheme.value = decision.theme;
    reviewBlocker.checked = decision.blocker;
    reviewCommitment.checked = decision.commitment;
    if (resetReview) resetReview.hidden = !overrides.has(selected);
  }

  function renderEvaluation() {
    const itemDecisions = decisions();
    const hasEvaluation = Boolean(evaluation);
    get('no-results').hidden = hasEvaluation;
    get('results').hidden = !hasEvaluation;
    get('threshold-value').textContent = percent.format(threshold());
    renderInbox(itemDecisions);
    renderInspector(itemDecisions[selected]);
    if (hasEvaluation) renderChart(itemDecisions);
  }

  function invalidateEvaluation() {
    pending?.abort();
    pending = null;
    evaluation = null;
    overrides.clear();
    runButton.disabled = !live && !hasRecording;
    setStatus(runButton.disabled ? 'Sample results are unavailable.' : '');
    renderEvaluation();
  }

  function loadNotes(items) {
    notes = items.map((note) => ({ ...note }));
    selected = 0;
    renderEditor();
    invalidateEvaluation();
  }

  function updateNote() {
    notes[selected] = { source: sourceInput.value, text: textInput.value };
    invalidateEvaluation();
  }

  function showEvaluation(data, message) {
    evaluation = data;
    overrides.clear();
    renderEvaluation();
    setStatus(message, 'complete');
    if (window.matchMedia('(max-width: 760px)').matches) get('inspector-title').focus();
  }

  if (live) {
    sourceInput.addEventListener('change', updateNote);
    textInput.addEventListener('input', updateNote);
    get('sample').addEventListener('click', () => loadNotes(example));
    get('blank').addEventListener('click', () => {
      loadNotes([{ source: Object.keys(sources)[0], text: '' }]);
      textInput.focus();
    });
    addButton.addEventListener('click', () => {
      if (notes.length >= MAX_NOTES) return;
      notes.push({ source: Object.keys(sources)[0], text: '' });
      selected = notes.length - 1;
      renderEditor();
      invalidateEvaluation();
      textInput.focus();
    });
    removeButton.addEventListener('click', () => {
      if (notes.length <= 1) return;
      notes.splice(selected, 1);
      selected = Math.min(selected, notes.length - 1);
      renderEditor();
      invalidateEvaluation();
      textInput.focus();
    });
  } else if (hasRecording) {
    runButton.addEventListener('click', () => {
      if (evaluation) {
        thresholdInput.value = thresholdInput.defaultValue;
        selected = 0;
        inbox.scrollTop = 0;
        renderEditor();
      }
      showEvaluation(recorded, 'Recorded results are ready. Select a note to inspect the model’s answers.');
      runButton.textContent = 'Reset sample results';
    });
  }
  thresholdInput.addEventListener('input', renderEvaluation);
  get('confirm').addEventListener('click', () => {
    if (!evaluation || !Object.hasOwn(themes, reviewTheme.value)) return;
    overrides.set(selected, {
      theme: reviewTheme.value,
      blocker: reviewBlocker.checked,
      commitment: reviewCommitment.checked,
    });
    renderEvaluation();
  });
  resetReview?.addEventListener('click', () => {
    overrides.delete(selected);
    renderEvaluation();
    get('confirm').focus();
  });

  form.addEventListener('submit', async (event) => {
    event.preventDefault();
    if (!live || pending) return;
    const items = notes.map((note) => ({ ...note, text: note.text.trim() }));
    const invalidIndex = items.findIndex((note) =>
      !Object.hasOwn(sources, note.source) || !note.text || note.text.length > 700);
    if (invalidIndex !== -1) {
      selected = invalidIndex;
      renderEditor();
      renderEvaluation();
      textInput.focus();
      setStatus('Enter up to 700 characters of feedback for every note.', 'error');
      return;
    }

    const controller = new AbortController();
    pending = controller;
    runButton.disabled = true;
    setStatus('The decision model is assessing the feedback.', 'loading');

    try {
      const headers = { 'Content-Type': 'application/json' };
      const key = apiKey?.value.trim();
      if (key) headers['X-Portfolio-Preview-Key'] = key;
      const response = await fetch(form.dataset.evaluationUrl, {
        method: 'POST',
        headers,
        body: JSON.stringify({ items }),
        signal: controller.signal,
        cache: 'no-store',
        mode: 'same-origin',
        redirect: 'error',
      });
      const data = await response.json().catch(() => null);
      if (pending !== controller) return;
      if (!response.ok) {
        const message = typeof data?.error === 'string' ? data.error : 'The decision model could not assess this batch. Try again.';
        if (keyDetails && ([401, 403, 503].includes(response.status) || /api key/i.test(message))) keyDetails.open = true;
        setStatus(message, 'error');
        return;
      }
      if (!validEvaluation(data, items.length, themes)) {
        throw new Error('Incomplete feedback decisions');
      }
      showEvaluation(data, `The model assessed ${noteCount(items.length)}. Select a note to inspect the result.`);
    } catch {
      if (pending === controller) setStatus('The decision model could not assess this batch. Try again.', 'error');
    } finally {
      if (pending === controller) {
        pending = null;
        runButton.disabled = false;
      }
    }
  });

  loadNotes(example);
}
