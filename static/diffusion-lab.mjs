import { STEPS, gaussianField, mixPixel, weights } from './diffusion-math.mjs';
import { TRAIN_STEP, fitDenoiser, evaluateDenoiser } from './diffusion-fit.mjs';

const byId = id => document.getElementById(id);
const image = byId('image');
const { width, height } = image;
const word = byId('word');
const slider = byId('step');
const frames = [...document.querySelectorAll('.frame')];
const bitmap = new ImageData(width, height);
const mask = document.createElement('canvas');
mask.width = width;
mask.height = height;
const brush = mask.getContext('2d', { willReadFrequently: true });
const fmt = value => value.toFixed(3).replace('-0.000', '0.000').replace('-', '−');
let clean;
let seed = 1701;
let epsilon = gaussianField(width * height, seed);
let selected = 0;
let step = Number(slider.value);
let animation;
let model;
let noticeTimer;

// Render a glyph mask once per edit. A fully covered pixel maps to +1.
function rasterize(text) {
  brush.clearRect(0, 0, width, height);
  brush.font = '700 200px "Space Grotesk", Inter, sans-serif';
  const box = brush.measureText(text);
  const w = box.actualBoundingBoxLeft + box.actualBoundingBoxRight;
  const h = box.actualBoundingBoxAscent + box.actualBoundingBoxDescent;
  if (w > 0 && h > 0) {
    const scale = Math.min(width * .79 / w, height * .54 / h);
    brush.save();
    brush.translate(width / 2, height / 2);
    brush.scale(scale, scale);
    brush.fillText(text, box.actualBoundingBoxLeft - w / 2, box.actualBoundingBoxAscent - h / 2);
    brush.restore();
  }
  const pixels = brush.getImageData(0, 0, width, height).data;
  const values = new Float32Array(width * height);
  for (let i = 0; i < values.length; i++) values[i] = pixels[i * 4 + 3] / 127.5 - 1;
  return values;
}

// Fixed false-color scale. Clipping affects only the display, never the math.
const palette = (() => {
  const stops = [
    [-2, 4, 6, 14], [-1, 8, 11, 22], [-.58, 16, 15, 37], [-.3, 47, 30, 91],
    [.06, 133, 86, 220], [.29, 176, 142, 251], [.46, 33, 135, 142],
    [1, 97, 245, 210], [1.6, 198, 255, 243], [2, 240, 255, 253]
  ];
  const colors = new Uint8ClampedArray(1025 * 4);
  for (let n = 0; n <= 1024; n++) {
    const value = n / 256 - 2;
    const i = stops.findIndex(([level], i) => i && level >= value);
    const a = stops[i - 1], b = stops[i];
    const part = (value - a[0]) / (b[0] - a[0]);
    for (let c = 1; c <= 3; c++) colors[4 * n + c - 1] = a[c] + part * (b[c] - a[c]);
    colors[4 * n + 3] = 255;
  }
  return new Uint32Array(colors.buffer);
})();
const scale = new ImageData(new Uint8ClampedArray(palette.buffer), palette.length, 1);
byId('scale').getContext('2d').putImageData(scale, 0, 0);

function paint(canvas, level, values = clean) {
  const pixels = canvas === image ? bitmap : new ImageData(width, height);
  const colors = new Uint32Array(pixels.data.buffer);
  for (let i = 0; i < values.length; i++) {
    const x = mixPixel(values[i], epsilon[i], level);
    colors[i] = palette[Math.max(0, Math.min(1024, Math.round(512 + x * 256)))];
  }
  canvas.getContext('2d', { alpha: false }).putImageData(pixels, 0, 0);
}

function drawChart() {
  for (const key of ['signal', 'noise']) {
    const points = [];
    for (let t = 0; t <= STEPS; t += 5) {
      points.push(400 * t / STEPS + ' ' + 160 * (1 - weights(t)[key]));
    }
    const line = 'M' + points.join('L');
    byId(key + '-line').setAttribute('d', line);
    byId(key + '-area').setAttribute('d', line + 'V160H0Z');
  }
}

// The enlarged neighborhood, swatch and equation all use the displayed pixel.
function inspect(level) {
  const x = selected % width, y = Math.floor(selected / width);
  const target = byId('target');
  target.style.left = (x + .5) / width * 100 + '%';
  target.style.top = (y + .5) / height * 100 + '%';
  const zoom = byId('zoom').getContext('2d');
  zoom.clearRect(0, 0, 11, 11);
  zoom.putImageData(bitmap, 5 - x, 5 - y);
  byId('xy').textContent = '(' + x + ', ' + y + ')';
  const term = (weight, value) => fmt(weight) + ' × ' + fmt(value) + ' ≈ ' + fmt(weight * value);
  byId('signal-term').textContent = term(level.signal, clean[selected]);
  byId('noise-term').textContent = term(level.noise, epsilon[selected]);
  byId('result').textContent = '≈ ' + fmt(mixPixel(clean[selected], epsilon[selected], level));
  const rgb = bitmap.data.subarray(selected * 4, selected * 4 + 3);
  byId('swatch').style.backgroundColor = 'rgb(' + rgb.join(',') + ')';
}

function setView(pixel) {
  byId('show-schedule').setAttribute('aria-pressed', String(!pixel));
  byId('show-pixel').setAttribute('aria-pressed', String(pixel));
  byId('pixel').hidden = byId('target').hidden = !pixel;
  byId('schedule').hidden = pixel;
  if (pixel) inspect(weights(step));
}

function render(t) {
  step = t;
  const level = weights(t);
  const progress = t / STEPS * 100 + '%';
  slider.value = String(t);
  slider.style.setProperty('--progress', progress);
  byId('position').textContent = t.toLocaleString('en-US');
  const cursor = byId('cursor');
  cursor.style.left = progress;
  for (const key of ['signal', 'noise']) {
    byId(key + '-value').textContent = fmt(level[key]);
    cursor.querySelector('.' + key).style.top = (1 - level[key]) * 100 + '%';
  }
  for (const frame of frames) {
    if (t === Number(frame.dataset.step)) frame.setAttribute('aria-current', 'step');
    else frame.removeAttribute('aria-current');
  }
  paint(image, level);
  byId('notice').hidden = true;
  if (!byId('pixel').hidden) inspect(level);
  if (!animation) byId('play-label').textContent = t === STEPS ? 'Replay' : 'Play';
}

function pause() {
  cancelAnimationFrame(animation);
  animation = undefined;
  byId('play-label').textContent = step === STEPS ? 'Replay' : 'Play';
  byId('play-icon').setAttribute('d', 'M6 4 19 12 6 20Z');
}

function jump(t) {
  pause();
  render(t);
}

function play() {
  if (animation) return pause();
  if (step === STEPS) render(0);
  let previous = performance.now();
  let position = step;
  function tick(now) {
    position += Math.max(0, now - previous) * Number(byId('speed').value) * STEPS / 10000;
    previous = now;
    render(Math.min(STEPS, Math.floor(position)));
    if (step === STEPS) pause();
    else animation = requestAnimationFrame(tick);
  }
  byId('play-icon').setAttribute('d', 'M6 5h4v14H6ZM14 5h4v14h-4Z');
  byId('play-label').textContent = 'Pause';
  animation = requestAnimationFrame(tick);
}

function showExample() {
  const level = weights(TRAIN_STEP);
  paint(byId('test-input'), level);
  byId('estimate-label').textContent = model ? 'After training' : 'Before training';
  byId('train-label').textContent = model ? 'Reset model' : 'Train and test';
  byId('fit-details').hidden = !model;
  if (!model) {
    // With zero predicted noise, x_hat = x_t / signal.
    paint(byId('test-output'), { signal: 1, noise: level.noise / level.signal });
    byId('fit-details').open = false;
    byId('scores').textContent = 'Before training, the model predicts zero noise. Its estimate is the noisy image divided by the signal weight.';
    return;
  }
  const result = evaluateDenoiser(model, clean, epsilon, width);
  paint(byId('test-output'), weights(0), result.estimate);
  byId('scores').textContent = 'Mean squared error in the noise prediction was ' + fmt(result.baselineMSE) +
    ' before training and ' + fmt(result.noiseMSE) + ' after. Look for softened edges where the model missed some detail.';
  const sign = model.neighborWeight < 0 ? ' − ' : ' + ';
  byId('fit-rule').textContent = 'Predicted noise ≈ ' + fmt(model.pixelWeight) + ' × noisy pixel' +
    sign + fmt(Math.abs(model.neighborWeight)) + ' × neighbor average';
  byId('reconstruction').textContent = 'Clean estimate ≈ (noisy pixel − ' + fmt(level.noise) +
    ' × predicted noise) / ' + fmt(level.signal);
}

// These stills use the same noise field and raster as the main preview.
function refresh() {
  for (const frame of frames) {
    paint(frame.querySelector('canvas'), weights(Number(frame.dataset.step)));
  }
  showExample();
  render(step);
}

function updateText() {
  const text = word.value.trim();
  byId('count').textContent = word.value.length + '/' + word.maxLength;
  byId('empty').hidden = !!text;
  for (const element of [slider, ...frames, byId('play'), byId('reset'), byId('shuffle'), byId('train')]) {
    element.disabled = !text;
  }
  clean = rasterize(text);
  // Start on a fully inked pixel as close as possible to the center.
  selected = (height / 2) * width + width / 2;
  let distance = Infinity;
  for (let i = 0; i < clean.length; i++) {
    if (clean[i] < .99) continue;
    const d = (i % width - width / 2) ** 2 + (Math.floor(i / width) - height / 2) ** 2;
    if (d < distance) { selected = i; distance = d; }
  }
  refresh();
}

byId('play').addEventListener('click', play);
byId('reset').addEventListener('click', () => jump(0));
slider.addEventListener('input', () => jump(Number(slider.value)));
for (const frame of frames) {
  frame.addEventListener('click', () => {
    jump(Number(frame.dataset.step));
    if (image.getBoundingClientRect().top < 0) {
      image.closest('.simulator').scrollIntoView({ block: 'start', behavior: 'instant' });
      slider.focus({ preventScroll: true });
    }
  });
}
document.addEventListener('visibilitychange', () => { if (document.hidden) pause(); });
word.addEventListener('input', () => {
  pause();
  step = 0;
  updateText();
});
byId('shuffle').addEventListener('click', () => {
  pause();
  epsilon = gaussianField(clean.length, ++seed);
  refresh();
  const notice = byId('notice');
  byId('status').textContent = step ? 'New noise at step ' + step : notice.textContent;
  if (step === 0) {
    notice.hidden = false;
    clearTimeout(noticeTimer);
    noticeTimer = setTimeout(() => { notice.hidden = true; }, 2300);
  }
});
byId('train').addEventListener('click', () => {
  model = model ? null : fitDenoiser(rasterize('LIGHT'), gaussianField(clean.length, 42), width);
  showExample();
});

byId('show-schedule').addEventListener('click', () => setView(false));
byId('show-pixel').addEventListener('click', () => setView(true));
function selectPixel(x, y) {
  selected = Math.min(width - 1, Math.max(0, x)) + width * Math.min(height - 1, Math.max(0, y));
  setView(true);
}

image.addEventListener('click', event => {
  const rect = image.getBoundingClientRect();
  const x = Math.floor((event.clientX - rect.left) * width / rect.width);
  const y = Math.floor((event.clientY - rect.top) * height / rect.height);
  selectPixel(x, y);
});
image.addEventListener('keydown', event => {
  let x = selected % width, y = Math.floor(selected / width);
  switch (event.key) {
    case 'ArrowLeft': x--; break;
    case 'ArrowRight': x++; break;
    case 'ArrowUp': y--; break;
    case 'ArrowDown': y++; break;
    case 'Escape': setView(false); return;
    case 'Enter': case ' ': break;
    default: return;
  }
  event.preventDefault();
  selectPixel(x, y);
  byId('status').textContent = 'Pixel ' + byId('xy').textContent + ', value ' + byId('result').textContent;
});

const chart = byId('chart');
function seek(event) {
  if (slider.disabled) return;
  const rect = chart.getBoundingClientRect();
  const ratio = Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width));
  jump(Math.round(ratio * STEPS));
}
chart.addEventListener('pointerdown', event => {
  chart.setPointerCapture(event.pointerId);
  seek(event);
});
chart.addEventListener('pointermove', event => {
  if (chart.hasPointerCapture(event.pointerId)) seek(event);
});
byId('guide-open').addEventListener('click', () => {
  pause();
  byId('guide').showModal();
});

// A small grid dissolving into scattered pixels beside the title.
function drawMark() {
  const pen = byId('mark').getContext('2d');
  const offsets = gaussianField(256, 44);
  for (let col = 0; col < 13; col++) {
    const t = col / 12;
    for (let row = 0; row < 5; row++) {
      const i = 2 * (col * 5 + row);
      const size = 10 - 5 * t;
      pen.fillStyle = 'rgba(' + [97 + 93 * t, 240 - 90 * t, 210 + 45 * t, 1 - t * .65].join(',') + ')';
      pen.fillRect(2 + col * 15 + offsets[i] * t * 9, 14 + row * 14 + offsets[i + 1] * t * 12, size, size);
    }
  }
}

drawMark();
drawChart();
// Make the controls usable even if the display font is slow to load.
updateText();
if (!document.fonts.check('700 200px "Space Grotesk"')) {
  document.fonts.load('700 200px "Space Grotesk"').then(updateText, () => {});
}
