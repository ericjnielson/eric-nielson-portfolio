import example from './diffusion-example.mjs?v=8';
import {buildTimeline, pointAt} from './diffusion-timeline.mjs?v=6';

const $ = id => document.getElementById(id);
const write = (id, value) => { $(id).textContent = value; };
const prompt = $('prompt'), length = $('size'), range = $('step');
const filePreview = location.protocol === 'file:';
const comparisonIntro = $('intro-text').textContent;
const initialNote = filePreview
  ? 'Offline preview · Replay the recorded poem.'
  : ['127.0.0.1', 'localhost'].includes(location.hostname) ? 'Local preview · Inference runs on this computer.'
  : $('privacy').textContent;
const percent = p => p > 0 && p < .0005 ? '<0.1%' : (p * 100).toFixed(1) + '%';
const position = i => String(i + 1).padStart(2, '0');
const tokenName = s => s === '<|pad|>' ? 'PAD' : s === '<|im_end|>' ? 'END'
  : s.trim() || s.replaceAll('\n', '↵').replaceAll(' ', '␣').replaceAll('\t', '⇥') || '∅';
const rowAt = (frame, slot) => frame.rows.find(r => r.slot === slot);
const pausePath = 'M5 4h5v16H5ZM14 4h5v16h-5Z';
const playPath = $('play-icon').getAttribute('d');
const arrowPath = $('generate-icon').getAttribute('d');

let run, step, selected, playing, timer, controller, points;
let failure = '', preview = false, realtime = false;
let origin = null, pausedAt = 0;
const paired = () => $('compare').checked;
const received = () => points.length - 1;
const complete = frame => frame?.answer !== undefined;
const finished = () => complete(run.frames.at(-1)) && (!paired() || complete(run.autoregressive.at(-1)));
const pass = frames => frames === run.frames ? points[step].left : points[step].right;
const live = () => Boolean(controller) && !finished();
const seconds = ms => (ms / 1000).toFixed(2) + ' s';
const duration = ms => ms < 1000 ? Math.round(ms) + ' ms' : seconds(ms);

const warmup = $('warmup-status');
function showWarmup(state) {
  warmup.hidden = false;
  warmup.dataset.state = state;
  warmup.textContent = state === 'ready' ? 'Models ready' :
    state === 'loading' ? 'Loading both models…' : 'Models load on demand';
}

async function preloadModels() {
  if (filePreview) return;
  showWarmup('loading');
  // Generation has its own request and abort signal. It can start immediately,
  // even if this best-effort request is slow or unavailable.
  const attempt = new AbortController();
  const timeout = setTimeout(() => attempt.abort(), 60000);
  try {
    const response = await fetch($('composer').dataset.warmup, {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: '{}',
      credentials: 'omit', cache: 'no-store', signal: attempt.signal
    });
    if (response.ok && (await response.json()).ready === true) showWarmup('ready');
  } catch {
    // The generation endpoint can still initialize the models on demand.
  } finally {
    clearTimeout(timeout);
    if (warmup.dataset.state === 'loading') showWarmup('fallback');
  }
}

function rebuild() {
  points = buildTimeline(run.frames, paired() ? run.autoregressive : null, realtime, live());
}

function reset(data, mode) {
  clearTimeout(timer);
  timer = null;
  playing = preview = false;
  step = 0;
  selected = -1;
  failure = '';
  origin = null;
  pausedAt = 0;
  run = {autoregressive: [], ...data, mode};
  rebuild();
}

function seeExample(intro = false) {
  reset(example, 'example');
  length.value = example.size;
  prompt.value = example.prompt;
  resize();
  preview = intro;
  if (intro) show(realtime ? pointAt(points, run.frames[5].elapsedMs) : 6);
  else { show(0); play(); }
}

function resize() {
  prompt.style.height = 'auto';
  prompt.style.height = prompt.scrollHeight + 'px';
}

function edit() {
  if (live()) return;
  resize();
  reset({prompt: prompt.value, size: Number(length.value), frames: []}, 'draft');
  show(0);
}

function show(n, slot) {
  step = n;
  pausedAt = points[n].ms;
  const left = run.frames[pass(run.frames) - 1];
  selected = slot ?? left?.accepted[0] ?? -1;
  paint();
  const notice = [realtime ? seconds(points[step].ms) : `Step ${step}.`];
  if (complete(left) && points[step - 1]?.left !== points[step].left) notice.push('Diffusion. ' + left.answer);
  if (paired()) {
    const right = run.autoregressive[pass(run.autoregressive) - 1];
    if (complete(right) && points[step - 1]?.right !== points[step].right) notice.push('Autoregressive. ' + right.answer);
  }
  write('announce', notice.join(' '));
}

function pause() {
  clearTimeout(timer);
  timer = null;
  if (playing && realtime && origin !== null) pausedAt = performance.now() - origin;
  playing = preview = false;
  controls();
}

function play() {
  if (preview || (step === received() && !live())) show(0);
  playing = true;
  preview = false;
  origin = performance.now() - pausedAt;
  schedule();
}

// Use a single wall-clock origin for the whole replay. Delayed callbacks and
// network bursts can skip a paint, but never add a delay to each model pass.
function schedule() {
  if (playing && realtime && origin !== null) {
    const due = pointAt(points, performance.now() - origin);
    if (due > step) show(due);
  }
  if (step === received() && !live()) playing = false;
  if (playing && !timer && step < received()) {
    if (realtime) {
      const delay = origin + points[step + 1].ms - performance.now();
      timer = setTimeout(() => { timer = null; schedule(); }, Math.max(0, delay));
    } else {
      timer = setTimeout(advance, (step ? 700 : 350) / Number($('speed').value));
    }
  }
  controls();
}

function advance() {
  timer = null;
  if (step < received()) show(step + 1);
  schedule();
}

function changeTiming(next) {
  if (realtime === next) return;
  const ms = points[step].ms;
  clearTimeout(timer);
  timer = null;
  realtime = next;
  rebuild();
  // Match the latest moment represented in the previous view, using only
  // passes already received. Switching views never submits a new prompt.
  show(pointAt(points, ms));
  if (playing && origin !== null) origin = performance.now() - points[step].ms;
  schedule();
}

const failures = {
  busy: 'The model is busy. Try again in a few seconds.',
  rate_limit: 'The lab is at capacity. Try again in a minute.',
  prompt_too_long: 'This prompt uses too many tokens. Try a shorter question.',
  timeout: 'The run timed out. Try a shorter prompt or fewer tokens.',
  timing: 'This server did not send generation times. Try the recorded example.',
  unavailable: 'The server could not finish this run. Retry or play the recorded example.',
  offline: 'Could not reach the model server. Check your connection or play the example.'
};

function interrupt(message = '') {
  controller?.abort();
  controller = null;
  failure = message;
  run.mode = 'stopped';
  rebuild();
  pause();
  paint();
  write('announce', failure || 'Generation stopped.');
}

async function streamFrames(signal) {
  const response = await fetch($('composer').action, {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({prompt: run.prompt, size: run.size, timed: true, mode: paired() ? 'compare' : 'diffusion'}),
    signal, credentials: 'omit', cache: 'no-store'
  });
  if (!response.ok) {
    const detail = await response.json().catch(() => ({}));
    if (!signal.aborted) interrupt(failures[detail.code] || failures.unavailable);
    return;
  }
  if (!response.headers.get('Content-Type')?.startsWith('application/x-ndjson')) {
    throw new Error('Unexpected response format');
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  try {
    while (!signal.aborted) {
      const {value, done} = await reader.read();
      if (signal.aborted || done) break;
      buffer += decoder.decode(value, {stream: true});
      const lines = buffer.split('\n');
      buffer = lines.pop();
      for (const line of lines) {
        if (!line) continue;
        const data = JSON.parse(line);
        if (data.type === 'error') {
          interrupt(failures[data.code] || failures.unavailable);
          return;
        }
        if (data.type === 'ready') {
          origin = performance.now();
          run.offset = data.offset;
          run.autoregressiveOffset = data.autoregressiveOffset;
          if (paired() && !run.autoregressiveOffset) throw new Error('Comparison is unavailable');
          if (paired()) showWarmup('ready');
        }
        if (data.type !== 'frame') continue;
        if (origin === null || [data.frame, data.autoregressive].some(frame =>
          frame && (!Number.isFinite(frame.elapsedMs) || frame.elapsedMs < 0))) {
          interrupt(failures.timing);
          return;
        }
        if (data.frame) run.frames.push(data.frame);
        if (data.autoregressive) run.autoregressive.push(data.autoregressive);
        if (finished()) controller = null;
        rebuild();
        if (!step) emptyPanel();
        schedule();
        if (finished()) return;
      }
    }
    if (!signal.aborted && !finished()) interrupt(failures.unavailable);
  } finally {
    reader.releaseLock();
  }
}

async function generate(e) {
  e.preventDefault();
  if (live()) return interrupt();
  if (filePreview || !prompt.value.trim()) return;
  reset({prompt: prompt.value.trim(), size: Number(length.value), frames: []}, 'live');
  controller = new AbortController();
  const current = controller;
  const timeout = setTimeout(() => {
    if (controller === current) interrupt(failures.timeout);
  }, 105000);
  playing = true;
  show(0);
  try {
    await streamFrames(current.signal);
  } catch {
    if (controller === current) interrupt(failures.offline);
  } finally {
    clearTimeout(timeout);
  }
}

window.addEventListener('pagehide', () => { if (live()) interrupt(); });

function controls() {
  const active = live();
  const last = received();
  $('main').classList.toggle('solo', !paired());
  $('compare').disabled = active;
  $('main').classList.toggle('realtime', realtime);
  $('realtime').setAttribute('aria-pressed', String(realtime));
  $('synchronized').setAttribute('aria-pressed', String(!realtime));
  $('speed').parentElement.hidden = realtime;
  write('intro-text', paired() ? comparisonIntro : 'Watch a diffusion model turn masked positions into an answer, two tokens at a time.');
  write('example', filePreview ? 'Reset' : run.mode === 'example' ? 'New prompt' : 'Example');
  $('example').hidden = active;
  prompt.readOnly = length.disabled = active || filePreview;
  $('generate').disabled = filePreview || !prompt.value.trim();
  write('generate-label', active ? 'Stop' : failure ? 'Retry' : paired() ? 'Generate both' : 'Generate');
  $('generate-icon').setAttribute('d', active ? 'M5 5h14v14H5Z' : arrowPath);
  write('privacy', failure || (active ? (last ? 'Generating · Pause freezes playback' :
    'Waiting for the first model step…') : initialNote));
  $('play').disabled = !last;
  $('play-icon').setAttribute('d', playing ? pausePath : playPath);
  write('play-label', playing ? 'Pause' : preview ? 'Play from start' :
    step === last && last && !active ? 'Replay' : 'Play');
  $('back').disabled = !step;
  $('forward').disabled = step >= last;
  const limit = paired() ? run.size * (realtime ? 1.5 : 1) : run.size / 2;
  range.max = active ? limit : last || limit;
  range.value = step;
  range.disabled = !last;
  range.style.setProperty('--progress', (step / Number(range.max)) * 100 + '%');
  const total = Number(range.max);
  const timestamp = seconds(points[step].ms);
  const label = active ? `Step ${step} · Live` : `Step ${step} / ${total}`;
  const time = active || !last ? timestamp : timestamp + ' / ' + seconds(points[last].ms);
  range.setAttribute('aria-valuetext', realtime ? `Event ${step} at ${timestamp}` : label);
  write('fraction', realtime ? time : label);
  write('sync-note', realtime ? 'Measured from model readiness. Loading time excluded.' :
    paired() ? 'One pass per model at a time. Clocks show actual generation time.' :
      'One diffusion pass per step. Clocks show actual generation time.');
  const status = failure ? 'Run interrupted' : active && !last ? 'Starting model' :
    run.mode === 'example' ? 'Recorded example' : run.mode === 'draft' ? 'Ready to generate' :
    run.mode === 'stopped' ? 'Stopped' : active ? (playing ? 'Generating' : 'Paused') : 'Your run';
  write('state', status);
  $('state').toggleAttribute('data-active', run.mode === 'live' && !failure);
}

function emptyPanel() {
  $('predictions').hidden = true;
  $('empty-results').hidden = false;
  const loading = live() && !received();
  $('load-progress').hidden = !loading;
  const heading = failure ? 'Run interrupted' :
    loading ? 'Waiting for predictions…' :
    run.mode === 'stopped' ? 'Generation stopped' : paired() ? 'Two different starting points' : 'All positions masked';
  write('empty-heading', heading);
  write('empty-description', failure || (loading ?
    'Generation starts as soon as setup finishes. Each step will appear here as it arrives.' :
    run.mode === 'draft' || !received() && !live() ?
    'Generate with your prompt or choose Example to replay a recorded run.' :
    paired() ? 'Diffusion starts with masks. The autoregressive model starts with an empty answer.' : 'The first pass scores the open positions in the first block.'));
}

// The same timeline drives both displays. Keep a completed side on its final
// frame when the other sampler still has work to do.
function response(ar, frames) {
  const prefix = ar ? 'ar-' : '';
  const n = pass(frames);
  const frame = frames[n - 1];
  const slots = $(prefix + 'slots'), passage = $(prefix + 'passage');
  slots.replaceChildren();
  passage.replaceChildren();
  const tokens = Array(run.size).fill(null);
  for (let j = 0; j < n; j++) {
    const f = frames[j];
    for (const i of f.accepted) tokens[i] = {at: j + 1, value: rowAt(f, i).top[0].token};
  }
  const done = complete(frame);
  const side = ar ? 'right' : 'left';
  const changed = n > 0 && points[step - 1]?.[side] !== n;
  const filled = ar ? n : n * 2;
  write(prefix + 'first-time', frame ? duration(frames[0].elapsedMs) : '…');
  write(prefix + 'elapsed', frame ? duration(frame.elapsedMs) : '0 ms');
  write(prefix + 'time-label', done ? 'Total time' : n ? `Pass ${n} at` : 'Elapsed');
  const left = run.size - filled;
  write(prefix + 'count', ar ? `${filled} / ${run.size} tokens` : `${filled} / ${run.size} positions filled`);
  write(prefix + 'remaining', done ? (ar && !frame.ended ? 'Token limit' : `Finished · Step ${n}`) :
    ar ? (n ? 'Next token →' : 'Empty answer') : `${left} masked`);
  passage.classList.toggle('long', filled > 18 || (frame?.text || frame?.answer || '').length > 86);
  if (done) passage.textContent = frame.answer || 'No text before the end marker. Try another prompt.';
  else if (ar) {
    // Decode cumulative text on the server, including pieces that span UTF-8 bytes.
    const text = frame?.text || '';
    const earlier = frames[n - 2]?.text || '';
    const boundary = text.startsWith(earlier) ? earlier.length : 0;
    passage.append(text.slice(0, boundary));
    const latest = document.createElement('span');
    if (changed) latest.className = 'new';
    latest.textContent = text.slice(boundary);
    passage.append(latest);
    const cursor = document.createElement('span');
    cursor.className = 'cursor';
    cursor.setAttribute('aria-hidden', 'true');
    passage.append(cursor);
  }
  const visible = frame && !ar ? (frame.block + 1) * 16 : 16;
  for (const [i, token] of tokens.entries()) {
    const current = changed && token?.at === n;
    const active = frame && rowAt(frame, i);
    const bar = document.createElement('button');
    bar.type = 'button';
    bar.className = token ? (current ? 'new' : 'old') : (done ? 'unused' : '');
    bar.disabled = !token && !active;
    bar.setAttribute('aria-pressed', String(ar ? current : i === selected && (changed || !done)));
    bar.title = `Position ${i + 1} · ` + (token ? `${tokenName(token.value)} · Step ${token.at}` :
      done ? 'Unused' : ar ? 'Unwritten' : 'Masked');
    bar.setAttribute('aria-label', bar.title);
    bar.onclick = () => {
      pause();
      const target = token ? points.findIndex(point => point[side] === token.at) : step;
      show(target, ar ? undefined : i);
      slots.children[i]?.focus({preventScroll: true});
    };
    slots.append(bar);
    if (ar || done || i >= visible) continue;
    const span = document.createElement('span');
    if (token) {
      span.textContent = token.value.replaceAll('<|pad|>', '').replaceAll('<|im_end|>', '');
      if (i === visible - 1 && visible < run.size) span.textContent = span.textContent.trimEnd();
      if (current) span.classList.add('new');
    } else {
      span.classList.add('mask');
      span.setAttribute('role', 'img');
      span.setAttribute('aria-label', 'mask');
    }
    if (i === selected) span.classList.add('focus');
    passage.append(span);
  }
  if (!ar && !done && visible < run.size) {
    const more = document.createElement('span');
    more.className = 'more';
    more.textContent = '+' + (run.size - visible);
    more.title = 'Masks in later blocks';
    passage.append(more);
  }
}

function predictions(ar, frames) {
  const prefix = ar ? 'ar-' : '';
  const n = pass(frames);
  const frame = frames[n - 1];
  const panel = $(prefix + 'prediction-title').closest('section');
  panel.classList.toggle('pending', !frame);
  panel.querySelector('.waiting').hidden = Boolean(frame);
  if (!frame) {
    write(prefix + 'pass', '0 passes');
    panel.querySelector('.waiting').textContent = run.mode === 'stopped' ?
      'This run stopped before the first prediction.' : 'Waiting for the first prediction.';
    return;
  }
  const row = ar ? frame.rows[0] : rowAt(frame, selected);
  const choices = $(prefix + 'choices');
  const values = $(prefix + 'values');
  const put = (key, value) => write(prefix + key, value);
  put('pass', complete(frame) ? `Finished at step ${n}` : `Step ${n}`);
  const accepted = frame.accepted.includes(row.slot);
  put('focus-word', `Position ${position(row.slot)} · ${accepted ? 'Chosen' : 'Still masked'}`);
  choices.replaceChildren();
  values.replaceChildren();
  let other = 1;
  const best = row.top[0];
  for (const {p, token, id, z} of row.top) {
    const item = document.createElement('li');
    const name = document.createElement('b');
    name.textContent = tokenName(token);
    name.title = `Token ${id} · ${JSON.stringify(token)}`;
    const bar = document.createElement('i');
    bar.style.setProperty('--value', p * 100 + '%');
    const number = document.createElement('span');
    number.textContent = percent(p);
    item.append(name, bar, number);
    choices.append(item);
    other -= p;
    const tr = values.insertRow();
    for (const cell of [name.textContent, z.toFixed(4), Math.exp(z - best.z).toFixed(5), number.textContent]) {
      tr.insertCell().textContent = cell;
    }
  }
  put('other', percent(Math.max(0, other)));
  put('caption', `Step ${n} · Position ${row.slot + 1} · Top 5 of ${panel.dataset.vocab}`);
  put('calculation', `For “${tokenName(best.token)}”, exp(${best.z.toFixed(4)} − ${best.z.toFixed(4)}) = 1. Divide by the total weight ${row.sum.toFixed(5)} to get ${percent(best.p)}.`);
  put('score-math', `1 / ${row.sum.toFixed(4)} ≈ ${percent(best.p)}`);
  put('score-note', `At position ${row.slot + 1}, “${tokenName(best.token)}” has the top score of ${best.z.toFixed(3)}. Softmax converts it to a probability.`);

  if (ar) {
    const second = row.top[1];
    put('decision', frame.ended ? 'The end token won. The model stopped without adding more text.' :
      `The next token is “${tokenName(best.token)}” at ${percent(best.p)}. The runner-up was “${tokenName(second.token)}” at ${percent(second.p)}.`);
    write('context-math', `${run.autoregressiveOffset} + ${n - 1} = ${run.autoregressiveOffset + n - 1} tokens`);
    write('context-note', 'The first number counts your prompt, a request for a brief reply and formatting. The second counts earlier answer tokens.');
    put('choose-math', `#${position(row.slot)} · ${tokenName(best.token)}`);
    put('choose-note', frame.ended ? 'The stop token ends the answer.' : complete(frame) ?
      'The answer reached the selected token limit.' : 'Append the most likely token. It becomes part of the context for the next step.');
    return;
  }

  const rank = frame.rows.filter(r => r.top[0].p > best.p || r.top[0].p === best.p && r.slot < row.slot).length + 1;
  const previous = n > 1 && rowAt(frames[n - 2], row.slot)?.top[0];
  const before = previous ? `Last step, “${tokenName(previous.token)}” led at ${percent(previous.p)}. ` : '';
  const why = accepted ? `“${tokenName(best.token)}” ranks ${rank} of ${frame.rows.length} across open positions.` :
    Math.abs(row.slot - frame.accepted[0]) === 1 ? 'This position neighbors the first pick, so it waits.' :
    `Position ${row.slot + 1} ranked ${rank} of ${frame.rows.length}. Other positions took priority.`;
  put('decision', before + why);
  const left = run.size - n * 2, ratio = left / run.size;
  write('mask-math', `${left} / ${run.size} ${Number.isInteger(ratio * 1000) ? '=' : '≈'} ${percent(ratio)}`);
  write('mask-note', frame.ended ? 'The answer ended early. The remaining positions stay unused.' :
    `Step ${n} filled two of the ${left + 2} remaining masks. The prompt stays visible.`);
  put('choose-math', frame.accepted.map(i => `#${position(i)} · ${percent(rowAt(frame, i).top[0].p)}`).join('   '));
  const [a, b] = frame.accepted;
  put('choose-note', `Of ${frame.rows.length} open positions in block ${frame.block + 1}, keep the most confident pick and ${Math.abs(a - b) === 1 ? 'the only other open position.' : 'the best pick at least two positions away.'}`);
}

function paint() {
  controls();
  response(false, run.frames);
  if (paired()) response(true, run.autoregressive);
  if (!step) return emptyPanel();
  $('empty-results').hidden = true;
  $('predictions').hidden = false;
  predictions(false, run.frames);
  if (paired()) predictions(true, run.autoregressive);
}

function move(by) {
  pause();
  const rows = run.frames[pass(run.frames) - 1].rows;
  const index = rows.findIndex(r => r.slot === selected);
  show(step, rows[(index + rows.length + by) % rows.length].slot);
}

$('guide-open').onclick = () => { if (playing) pause(); $('guide').showModal(); };
$('composer').onsubmit = generate;
prompt.oninput = edit;
length.onchange = edit;
prompt.onkeydown = e => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    if (!live() && !filePreview) $('composer').requestSubmit();
  }
};
$('play').onclick = () => playing ? pause() : play();
$('example').onclick = () => {
  if (filePreview) return seeExample(true);
  if (run.mode !== 'example') return seeExample();
  prompt.value = '';
  edit();
  prompt.focus();
};
$('back').onclick = () => { pause(); show(step - 1); };
$('forward').onclick = () => { pause(); advance(); };
range.oninput = () => {
  const target = Math.min(received(), Number(range.value));
  pause();
  show(target);
};
$('next').onclick = () => move(1);
$('prev').onclick = () => move(-1);
$('realtime').onclick = () => changeTiming(true);
$('synchronized').onclick = () => changeTiming(false);
$('speed').onchange = () => {
  clearTimeout(timer);
  timer = null;
  schedule();
};
$('compare').onchange = () => {
  pause();
  if (paired() && !run.autoregressive.length) edit();
  else {
    const ms = points[step].ms;
    rebuild();
    show(pointAt(points, ms));
  }
};
window.addEventListener('resize', resize);
preloadModels();
seeExample(true);
