import { Sentence } from './text-diffusion.mjs';

const el = id => document.getElementById(id);
const input = el('sentence');
const slider = el('step');
const passage = el('passage');
const samples = [
  ['She opened the door and stepped into the room.', [4, 7]],
  ['She poured a cup of tea and sat by the window.', [6, 11]],
  ['The United States Air Force was founded in 1947.', [3, 5]],
  ['He closed his eyes and took a deep breath.', [3, 8]],
  ['The book was published in the United Kingdom.', [4, 8]],
];
const percent = p => p > 0 && p < .0005 ? '<0.1%' : (100 * p).toFixed(1) + '%';
const plural = (n, one, many = one + 's') => n + ' ' + (n === 1 ? one : many);
const playPath = el('add-icon').getAttribute('d');
const predictPath = el('predict-icon').getAttribute('d');
const pausePath = 'M7 5h3v14H7ZM14 5h3v14h-3Z';

let sentence, worker, timer, pending;
let sample = 0, request = 0, busy = false, ready = false, failed = false;
let rows = [], selected = null, mode = 'idle';
const current = () => rows.find(row => row.index === selected);
const valid = () => sentence.slots.length > 0 && sentence.slots.length <= 24;

// Keep a single inference in flight. While the slider moves, replace queued
// work with the latest context and never apply a stale worker response.
function flush() {
  if (!ready || busy || !pending) return;
  busy = true;
  worker.postMessage(pending);
  pending = null;
}

function failure(error) {
  console.error('Could not run BERT Mini', error?.message || error);
  worker.terminate();
  failed = true;
  ready = busy = false;
  stop();
  draw();
}

function startModel() {
  failed = false;
  try {
    worker = new Worker(new URL('./text-worker.mjs', import.meta.url), { type: 'module' });
  } catch (error) {
    console.error('Model worker unavailable', error);
    failed = true;
    draw();
    return;
  }
  worker.onerror = failure;
  worker.onmessage = ({ data }) => {
    if (data.error) return failure(data.error);
    if (data.ready) {
      ready = true;
      flush();
      draw();
      return;
    }
    busy = false;
    if (data.id === request) {
      rows = data.rows;
      if (!current()) selected = rows.reduce((a, b) => a.top[0].probability >= b.top[0].probability ? a : b).index;
      draw();
      if (mode === 'predict') schedulePrediction();
    }
    flush();
  };
  worker.postMessage({ init: true });
  draw();
}

function refresh(focus = null) {
  request++;
  rows = [];
  selected = focus;
  pending = valid() && sentence.masked.size ? { id: request, parts: sentence.context() } : null;
  flush();
  draw();
}

function stop() {
  clearTimeout(timer);
  mode = 'idle';
}

function fitInput() {
  input.style.height = 'auto';
  input.style.height = input.scrollHeight + 'px';
}

function load(text, initial = []) {
  fitInput();
  stop();
  sentence = new Sentence(text, initial);
  refresh();
}

function showSample(index) {
  sample = index;
  input.value = samples[index][0];
  load(input.value, samples[index][1]);
}

function changeNoise(value) {
  sentence.setNoise(value);
  refresh();
}

function addNoise() {
  if (mode === 'add') {
    stop();
    draw();
    return;
  }
  stop();
  mode = 'add';
  function advance() {
    const next = sentence.hiddenWords + 1;
    if (next === sentence.order.length) stop();
    changeNoise(next);
    if (mode === 'add') timer = setTimeout(advance, 820);
  }
  advance();
}

function fill() {
  const row = current();
  if (!row) return;
  sentence.fill(row);
  const last = sentence.history.at(-1);
  el('announce').textContent = 'Predicted ' + last.word + ' at ' + percent(last.probability) + '. ' +
    plural(sentence.masked.size, 'mask') + ' remaining.';
  if (!sentence.masked.size) stop();
  refresh();
}

function schedulePrediction() {
  clearTimeout(timer);
  timer = setTimeout(fill, 1150);
}

function predict() {
  if (mode === 'predict') {
    stop();
    draw();
    return;
  }
  stop();
  mode = 'predict';
  if (!sentence.masked.size) {
    if (sentence.history.length) sentence.restore();
    else sentence.setNoise(Math.max(1, Math.round(sentence.order.length / 4)));
    refresh();
  } else {
    draw();
    if (current()) schedulePrediction();
  }
}

function choose(index) {
  stop();
  selected = index;
  draw();
}

function drawPassage() {
  const { slots, masked, history, gaps } = sentence;
  const count = masked.size;
  el('state').textContent = mode === 'add' ? 'Adding noise' : mode === 'predict' ? 'Predicting' :
    !valid() ? 'Your text' : count ? 'Masked text' : history.length ? 'Predicted text' : 'Clean text';
  el('state').toggleAttribute('data-active', !!history.length || mode === 'predict');
  el('remaining').textContent = valid() ? count + ' of ' + slots.length + ' masked' : '';
  const keepFocus = passage.contains(document.activeElement) ? document.activeElement.dataset.index : undefined;
  passage.replaceChildren();
  passage.classList.toggle('long', slots.length > 13 || count > 6 || input.value.length > 82);
  if (!valid()) {
    const prompt = document.createElement('span');
    prompt.className = 'message';
    prompt.textContent = slots.length ? 'Use 24 words or fewer.' : 'Type a sentence to get started.';
    passage.append(prompt);
  } else {
    const active = selected ?? [...masked][0];
    sentence.context().forEach((text, index) => {
      if (!slots.includes(index)) return passage.append(text);
      const button = document.createElement('button');
      button.type = 'button';
      button.dataset.index = index;
      const number = slots.indexOf(index) + 1;
      if (text === null) {
        button.className = 'mask';
        button.textContent = '[MASK]';
        button.setAttribute('aria-pressed', String(index === active));
        button.setAttribute('aria-label', 'Inspect [MASK] at word ' + number);
      } else {
        const guess = history.some(entry => entry.index === index);
        button.className = guess ? 'token guessed' : 'token';
        button.textContent = guess && number === 1 ? text[0].toUpperCase() + text.slice(1) : text;
        button.setAttribute('aria-label', 'Mask ' + button.textContent + ', word ' + number);
      }
      passage.append(button);
      if (String(index) === keepFocus) button.focus({ preventScroll: true });
    });
  }
  const all = count === slots.length && count > 0;
  el('hint').textContent = !valid() ? 'Use up to 24 words in English.' :
    all ? 'All words are hidden. With so little context, guesses may repeat.' :
    history.length ? 'Green words are predictions. Select one to hide it again.' :
    'Select a word to hide it, or type ___ for a blank.';
  slider.max = String(sentence.order.length || 1);
  slider.value = sentence.hiddenWords;
  slider.style.setProperty('--progress', (100 * slider.value / slider.max) + '%');
  slider.disabled = !valid() || !sentence.order.length;
  el('start-label').textContent = gaps.length ? 'Your input' : 'Clean text';
  el('fraction').textContent = valid() ? Math.round(100 * count / slots.length) + '% masked' : '';
}

function drawButtons() {
  el('add').disabled = !valid() || sentence.hiddenWords === sentence.order.length;
  el('predict').disabled = !valid() || failed;
  el('reset').disabled = !input.value;
  el('add-icon').setAttribute('d', mode === 'add' ? pausePath : playPath);
  el('predict-icon').setAttribute('d', mode === 'predict' ? pausePath : predictPath);
  el('add-label').textContent = mode === 'add' ? 'Pause' : 'Add noise';
  el('predict-label').textContent = mode === 'predict' ? 'Pause' : 'Predict text';
  el('model').toggleAttribute('data-offline', !ready);
}

function prompt(heading, description) {
  el('empty-results').hidden = false;
  el('empty-heading').textContent = heading;
  el('empty-description').textContent = description;
  el('retry').hidden = !failed;
}

function showResult() {
  el('finished').hidden = false;
  const known = sentence.history.filter(record => record.original !== null);
  const matched = known.filter(record => record.original.toLowerCase() === record.word).length;
  el('match').textContent = known.length ? matched + ' of ' + known.length + ' matched' : 'Text predicted';
  el('match-summary').textContent = known.length ? 'Compare the guesses with your original words. Capitalization is ignored.' :
    'You supplied blanks, so there are no original words to score.';
  el('answers').replaceChildren();
  for (const { original, word, probability } of sentence.history) {
    const row = el('answers').insertRow();
    row.insertCell().textContent = original ?? 'Blank';
    const prediction = row.insertCell();
    prediction.textContent = word;
    prediction.classList.toggle('different', !!original && original.toLowerCase() !== word);
    row.insertCell().textContent = percent(probability);
  }
}

function drawScores() {
  for (const id of ['predictions', 'finished', 'empty-results', 'append']) el(id).hidden = true;
  if (failed) return prompt('Could not load BERT Mini', 'Try loading the model again. Your text stays on this device.');
  if (!valid()) return prompt('Waiting for text', 'Try a short English sentence with a word you want the model to predict.');
  if (!sentence.masked.size) {
    if (sentence.history.length) return showResult();
    el('append').hidden = sentence.slots.length >= 24 || input.value.length + 4 > input.maxLength;
    return prompt('Which word should I predict?', 'Select a word to mask it, or press Predict text to hide and predict a few words automatically.');
  }
  if (!ready) return prompt('Loading BERT Mini…', 'The language model runs on this device.');
  const row = current();
  if (!row) return prompt('Scoring words…', 'Reading the visible context on both sides of each mask.');
  el('predictions').hidden = false;
  el('focus-word').textContent = 'Word ' + (sentence.slots.indexOf(row.index) + 1) + ' of ' + sentence.slots.length;
  el('prev').disabled = el('next').disabled = rows.length === 1;
  el('choices').replaceChildren();
  for (const { word, probability } of row.top) {
    const item = document.createElement('li');
    const label = document.createElement('b');
    label.textContent = word;
    const bar = document.createElement('i');
    bar.style.setProperty('--value', probability * 100 + '%');
    const value = document.createElement('span');
    value.textContent = percent(probability);
    item.append(label, bar, value);
    el('choices').append(item);
  }
  el('other').textContent = percent(row.other);
  el('one-label').textContent = 'Fill with “' + row.top[0].word + '”';
}

function drawMath() {
  const n = sentence.slots.length;
  const k = sentence.masked.size;
  const finished = !k && sentence.history.length;
  const candidate = finished ? sentence.history.at(-1) : current()?.top[0];
  el('mask-math').textContent = valid() ? k + ' / ' + n + ' = ' + percent(k / n) : 'Masked / total';
  el('mask-note').textContent = !valid() ? 'Every word or blank is one position.' :
    k ? 'Each mask hides one word. The model sees the blanks and the surrounding text.' :
    finished ? 'All blanks are filled. The model’s guesses can differ from your original text.' :
    'Move the slider to hide one more word at each step. Punctuation stays visible.';
  el('score-math').textContent = candidate ? 'P(' + candidate.word + (candidate.probability < .0005 ? ') < 0.1%' : ') ≈ ' + percent(candidate.probability)) : 'P(word | context)';
  el('score-note').textContent = candidate ?
    'BERT gave “' + candidate.word + '” a score of ' + candidate.logit.toFixed(2) + '. Softmax turns all 21,745 word scores into probabilities.' :
    'BERT scores possible words using the visible context on both sides of each blank.';
  el('fill-math').textContent = candidate ? '[MASK] → ' + candidate.word : '[MASK] → word';
  el('fill-note').textContent = finished ? 'Each prediction became context for the next guess. Restore the masks to try a different order.' :
    'Fill one mask with the top guess. The new word changes the context for every remaining blank.';
  el('calculation').textContent = candidate ?
    'For “' + candidate.word + '”, exp(' + candidate.logit.toFixed(3) + ') ≈ ' + Math.exp(candidate.logit).toPrecision(5) +
    '. Divide by the sum for all words (' + (Math.exp(candidate.logit) / candidate.probability).toPrecision(5) +
    ') to get ' + percent(candidate.probability) + '.' :
    'Select a mask to see a worked example using the model’s own scores.';
}

function draw() {
  drawPassage();
  drawButtons();
  drawScores();
  drawMath();
}

input.addEventListener('input', () => load(input.value));
window.addEventListener('resize', fitInput);
document.fonts.ready.then(fitInput);
el('append').addEventListener('click', () => {
  input.value = input.value.trimEnd().replace(/([.!?]*)$/, ' ___$1');
  load(input.value);
});
el('example').addEventListener('click', () => showSample((sample + 1) % samples.length));
el('add').addEventListener('click', addNoise);
el('predict').addEventListener('click', predict);
el('one').addEventListener('click', () => { stop(); fill(); });
el('reset').addEventListener('click', () => load(input.value));
el('repeat').addEventListener('click', () => { stop(); sentence.restore(); refresh(); });
el('retry').addEventListener('click', () => { refresh(); startModel(); });
slider.addEventListener('input', () => { stop(); changeNoise(Number(slider.value)); });
passage.addEventListener('click', event => {
  const button = event.target.closest('button');
  if (!button) return;
  const index = Number(button.dataset.index);
  if (sentence.masked.has(index)) return choose(index);
  stop();
  sentence.hide(index);
  refresh(index);
});
for (const [id, direction] of [['prev', -1], ['next', 1]]) {
  el(id).addEventListener('click', () => {
    const offset = rows.indexOf(current());
    choose(rows[(offset + direction + rows.length) % rows.length].index);
  });
}
el('guide-open').addEventListener('click', () => {
  stop();
  draw();
  el('guide').showModal();
});
document.addEventListener('visibilitychange', () => {
  if (document.hidden) { stop(); draw(); }
});

showSample(0);
startModel();
