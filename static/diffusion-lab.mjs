import example from './diffusion-example.mjs';

const $ = id => document.getElementById(id);
const write = (id, value) => { $(id).textContent = value; };
const prompt = $('prompt'), length = $('size'), range = $('step');
const initialNote = $('download').textContent;
const percent = p => p > 0 && p < .0005 ? '<0.1%' : (p * 100).toFixed(1) + '%';
const position = i => String(i + 1).padStart(2, '0');
const tokenName = s => s === '<|pad|>' ? 'PAD' : s === '<|im_end|>' ? 'END'
  : s.trim() || s.replaceAll('\n', '↵').replaceAll(' ', '␣').replaceAll('\t', '⇥') || '∅';
const rowAt = (frame, slot) => frame.rows.find(r => r.slot === slot);
const pausePath = 'M5 4h5v16H5ZM14 4h5v16h-5Z';
const playPath = $('play-icon').getAttribute('d');
const arrowPath = $('generate-icon').getAttribute('d');

let run, step, selected, playing, timer, worker, loading, waiting, autoFollow;
let failure = '', progress = 0, preview = false;
const busy = () => loading || waiting;
const finished = () => run.frames.at(-1)?.answer !== undefined;
const live = () => run.mode === 'live' && !failure && !finished();

function reset(data, mode) {
  clearTimeout(timer);
  playing = waiting = autoFollow = loading = preview = false;
  step = progress = 0;
  selected = -1;
  failure = '';
  run = {...data, mode};
}

function seeExample(intro = false) {
  reset(example, 'example');
  length.value = example.size;
  prompt.value = example.prompt;
  resize();
  preview = intro;
  if (intro) show(4);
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
  selected = slot ?? run.frames[n - 1]?.accepted[0] ?? -1;
  paint();
  const answer = run.frames[n - 1]?.answer;
  write('announce', answer !== undefined ? 'Answer. ' + answer : `Step ${n}. ${run.size - n * 2} masks left.`);
}

function pause() {
  clearTimeout(timer);
  playing = autoFollow = preview = false;
  controls();
}

function play() {
  if (preview || (step === run.frames.length && !live())) show(0);
  playing = autoFollow = true;
  preview = false;
  schedule();
}

function schedule() {
  clearTimeout(timer);
  if (step === run.frames.length && !live()) playing = false;
  if (playing && !busy()) timer = setTimeout(advance, step === run.frames.length ? 350 : 1150);
  controls();
}

function advance() {
  if (step < run.frames.length) show(step + 1);
  else if (live() && !busy()) {
    waiting = autoFollow = true;
    worker.postMessage({type: 'next'});
  }
  schedule();
}

function stopWorker() {
  worker?.terminate();
  worker = null;
  loading = waiting = playing = autoFollow = false;
  clearTimeout(timer);
}

function failed(phase) {
  stopWorker();
  failure = phase === 'loading'
    ? 'Check your connection and allow Hugging Face and jsDelivr. Try a desktop browser with several GB of free memory.'
    : 'Try a shorter prompt or 16 tokens on a desktop browser with more available memory.';
  write('announce', failure);
  paint();
}

function receive({data}) {
  if (data.type === 'error') return failed(data.phase);
  if (data.type === 'loading') {
    progress = data.percent;
    emptyPanel();
    return;
  }
  if (data.type === 'ready') {
    loading = false;
    run.offset = data.offset;
    paint();
    return schedule();
  }
  if (data.type === 'frame') {
    waiting = false;
    run.frames.push(data.frame);
    if (autoFollow) show(run.frames.length);
    else paint();
    schedule();
  }
}

function generate(e) {
  e.preventDefault();
  if (live()) {
    stopWorker();
    run.mode = 'stopped';
    write('announce', 'Generation stopped.');
    paint();
    return;
  }
  if (!prompt.value.trim()) return;
  reset({prompt: prompt.value.trim(), size: Number(length.value), frames: []}, 'live');
  playing = loading = autoFollow = true;
  show(0);
  try {
    if (!worker) {
      worker = new Worker(new URL('./diffusion-worker.mjs', import.meta.url), {type: 'module'});
      worker.onmessage = receive;
      worker.onerror = () => failed(loading ? 'loading' : 'inference');
    }
    worker.postMessage({type: 'start', prompt: run.prompt, size: run.size});
  } catch { failed('loading'); }
}

function controls() {
  const active = live();
  const last = run.frames.length;
  const canPlay = last > 0 || active;
  write('example', run.mode === 'example' ? 'New prompt' : 'Example');
  $('example').hidden = active;
  prompt.readOnly = length.disabled = $('example').disabled = active;
  $('generate').disabled = !prompt.value.trim();
  write('generate-label', active ? 'Stop' : failure ? 'Retry' : 'Generate');
  $('generate-icon').setAttribute('d', active ? 'M5 5h14v14H5Z' : arrowPath);
  write('download', failure ? 'Generation failed. Retry or play the example.' :
    worker && !loading ? 'Model ready · Your prompt stays in this browser' : initialNote);
  $('play').disabled = !canPlay || loading;
  $('play-icon').setAttribute('d', playing ? pausePath : playPath);
  write('play-label', playing ? 'Pause' : preview ? 'Play from noise' :
    step === last && last && !active ? 'Replay' : 'Play');
  $('back').disabled = !step;
  $('forward').disabled = step === last && (!active || busy());
  range.max = active ? run.size / 2 : last || run.size / 2;
  range.value = step;
  range.disabled = !last;
  range.style.setProperty('--progress', (step / Number(range.max)) * 100 + '%');
  write('end-label', !finished() && last && !active ? 'Last step' : 'Answer');
  const total = Number(range.max);
  range.setAttribute('aria-valuetext', `Step ${step} of ${total}`);
  write('fraction', `Step ${step} / ${total}`);
  const status = failure ? 'Run failed' : loading ? 'Loading model' :
    run.mode === 'example' ? 'Recorded example' : run.mode === 'draft' ? 'Ready to generate' :
    run.mode === 'stopped' ? 'Stopped' : active ? (playing || waiting ? 'Generating' : 'Paused') : 'Your run';
  write('state', status);
  $('state').toggleAttribute('data-active', run.mode === 'live' && !failure);
}

function emptyPanel() {
  $('predictions').hidden = true;
  $('empty-results').hidden = false;
  $('load-progress').hidden = !loading;
  $('load-progress').value = progress;
  const heading = failure ? 'Could not run the model' :
    loading ? (progress === 100 ? 'Preparing model…' : progress ? `Loading weights · ${progress}%` : 'Loading model…') :
    run.mode === 'stopped' ? 'Generation stopped' : 'All positions masked';
  write('empty-heading', heading);
  write('empty-description', failure || (loading ?
    'First use downloads the model. Your browser may cache it for future runs.' :
    run.mode === 'draft' || !run.frames.length && !live() ?
    'Press Generate to run your prompt, or Example to replay a recorded response.' :
    'The prompt stays fixed. The first pass will score every gap in the first 16 positions.'));
}

function inspect(n, slot) {
  pause();
  show(n, slot);
  $('slots').children[slot]?.focus({preventScroll: true});
}

function response(frame) {
  const slots = $('slots'), passage = $('passage');
  slots.replaceChildren();
  passage.replaceChildren();
  const tokens = Array(run.size).fill(null);
  for (let n = 1; n <= step; n++) {
    const f = run.frames[n - 1];
    for (const i of f.accepted) tokens[i] = {at: n, value: rowAt(f, i).top[0].token};
  }
  const complete = frame?.answer !== undefined;
  const left = run.size - step * 2;
  write('remaining', complete ? (left ? `${left} unused` : 'Answer complete') : `${left} / ${run.size} masked`);
  passage.classList.toggle('long', step > 9);
  if (complete) passage.textContent = frame.answer || 'No text before the end marker. Try another prompt.';
  const visible = step === 0 ? 16 : (frame.block + 1) * 16;
  for (const [i, token] of tokens.entries()) {
    const current = token?.at === step;
    const active = frame && rowAt(frame, i);
    const bar = document.createElement('button');
    bar.type = 'button';
    bar.className = token ? (current ? 'new' : 'old') : (complete ? 'unused' : '');
    bar.disabled = !token && !active;
    bar.setAttribute('aria-pressed', String(i === selected));
    bar.title = `Position ${i + 1} · ` + (token ? `${tokenName(token.value)} · Step ${token.at}` : complete ? 'Unused' : 'Masked');
    bar.setAttribute('aria-label', bar.title);
    bar.onclick = () => inspect(token?.at ?? step, i);
    slots.append(bar);

    if (complete || i >= visible) continue;
    const span = document.createElement('span');
    if (token) {
      span.textContent = token.value.replaceAll('<|pad|>', '').replaceAll('<|im_end|>', '');
      if (current) span.classList.add('new');
    } else {
      span.classList.add('mask');
      span.setAttribute('role', 'img');
      span.setAttribute('aria-label', 'mask');
    }
    if (i === selected) span.classList.add('focus');
    passage.append(span);
  }
  if (!complete && visible < run.size) {
    const more = document.createElement('span');
    more.className = 'more';
    more.textContent = '+' + (run.size - visible);
    more.title = 'Masks in later blocks';
    passage.append(more);
  }
}

function predictions(frame, row) {
  $('empty-results').hidden = true;
  $('predictions').hidden = false;
  const accepted = frame.accepted.includes(row.slot);
  write('focus-word', `Position ${position(row.slot)} · ${accepted ? 'Chosen' : 'Still masked'}`);
  $('choices').replaceChildren();
  $('values').replaceChildren();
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
    $('choices').append(item);
    other -= p;
    const tr = $('values').insertRow();
    for (const cell of [name.textContent, z.toFixed(4), Math.exp(z - best.z).toFixed(5), number.textContent]) {
      tr.insertCell().textContent = cell;
    }
  }
  write('other', percent(Math.max(0, other)));
  const rank = frame.rows.filter(r => r.top[0].p > best.p || r.top[0].p === best.p && r.slot < row.slot).length + 1;
  const previous = step > 1 && rowAt(run.frames[step - 2], row.slot)?.top[0];
  const before = previous ? `In the last step, “${tokenName(previous.token)}” led at ${percent(previous.p)}. ` : '';
  const why = accepted ? `“${tokenName(best.token)}” now ranks ${rank} of ${frame.rows.length} across open positions.` :
    Math.abs(row.slot - frame.accepted[0]) === 1 ? 'This position neighbors the first pick, so it waits.' :
    `Position ${row.slot + 1} ranked ${rank} of ${frame.rows.length}. Other positions took priority.`;
  write('decision', before + why);
  write('caption', `Step ${step} · Position ${selected + 1} · Top 5 of 64,401`);
  write('calculation', `For “${tokenName(best.token)}”, exp(${best.z.toFixed(4)} − ${best.z.toFixed(4)}) = 1. The weights sum to ${row.sum.toFixed(5)}. Divide 1 by that sum to get ${percent(best.p)}.`);
}

function math(frame, row) {
  const left = run.size - step * 2;
  const ratio = left / run.size;
  write('mask-math', `${left} / ${run.size} ${Number.isInteger(ratio * 1000) ? '=' : '≈'} ${percent(ratio)}`);
  write('mask-note', frame?.ended ? 'The answer ended early. The remaining positions stay unused.' :
    !step ? 'All answer positions start masked. The prompt stays visible.' :
    `Step ${step} filled two of the ${left + 2} remaining masks. The prompt stays visible.`);
  $('scores').hidden = !row;
  if (!row) {
    write('score-math', 'pᵢ = exp(zᵢ − m) / Z');
    write('score-note', 'The model will turn raw scores into probabilities for each position.');
    write('choose-math', '2 tokens / step');
    write('choose-note', 'The sampler prefers two high-confidence positions with a gap between them.');
    write('calculation', 'Advance one step to inspect the numbers.');
    return;
  }
  const winner = row.top[0];
  write('score-math', `1 / ${row.sum.toFixed(4)} ≈ ${percent(winner.p)}`);
  write('score-note', `At position ${selected + 1}, “${tokenName(winner.token)}” has the top score of ${winner.z.toFixed(3)}. Softmax converts it to a probability.`);
  write('choose-math', frame.accepted.map(i => `#${position(i)} · ${percent(rowAt(frame, i).top[0].p)}`).join('   '));
  const [a, b] = frame.accepted;
  write('choose-note', `Of ${frame.rows.length} open positions in block ${frame.block + 1}, keep the most confident pick and ${Math.abs(a - b) === 1 ? 'the only other open position.' : 'the best pick at least two positions away.'}`);
}

function paint() {
  controls();
  const frame = run.frames[step - 1];
  const row = frame && rowAt(frame, selected);
  response(frame);
  if (!row) emptyPanel();
  else predictions(frame, row);
  math(frame, row);
}

function move(by) {
  pause();
  const rows = run.frames[step - 1].rows;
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
    if (!live()) $('composer').requestSubmit();
  }
};
$('play').onclick = () => playing ? pause() : play();
$('example').onclick = () => {
  if (run.mode !== 'example') return seeExample();
  prompt.value = '';
  edit();
  prompt.focus();
};
$('back').onclick = () => { pause(); show(step - 1); };
$('forward').onclick = () => { pause(); advance(); };
range.oninput = () => {
  const target = Math.min(run.frames.length, Number(range.value));
  pause();
  show(target);
};
$('next').onclick = () => move(1);
$('prev').onclick = () => move(-1);
window.addEventListener('resize', resize);
seeExample(true);
