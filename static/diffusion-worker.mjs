import { MASK, BLOCK, PER_PASS, END_MARKER, denoise, promptText, answerText } from './diffusion-core.mjs';

const MODEL = 'kucukkanat/LFM2.5-Encoder-350M-Diffusion-ONNX';
const revision = 'ef1849c795f2187d2c456d0741a3c00e619fd3f1';
let model, tokenizer, Tensor, run;

async function load() {
  if (model) return;
  const lib = await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.min.js');
  lib.env.allowLocalModels = false;
  lib.env.backends.onnx.wasm.numThreads = 1;
  Tensor = lib.Tensor;
  tokenizer = await lib.AutoTokenizer.from_pretrained(MODEL, {revision});
  let last = -1;
  model = await lib.PreTrainedModel.from_pretrained(MODEL, {
    revision, dtype: 'q8', device: 'wasm',
    progress_callback(e) {
      if (e.status !== 'progress' || !e.file.endsWith('.onnx')) return;
      const percent = Math.floor(e.loaded * 100 / 423745989);
      if (percent <= last) return;
      last = percent;
      postMessage({type: 'loading', percent});
    }
  });
}

function start(prompt, size) {
  if (![16, 32, 64].includes(size) || !prompt.trim() || prompt.length > 240) throw new Error('Invalid input');
  const prefix = tokenizer(promptText(prompt)).input_ids.data;
  const offset = prefix.length;
  const ids = new Int32Array(offset + size).fill(MASK);
  ids.set(Array.from(prefix, Number));
  run = {ids, offset, left: size / PER_PASS};
  postMessage({type: 'ready', offset});
}

async function next() {
  const {ids, offset} = run;
  const shape = [1, ids.length];
  const input_ids = new Tensor('int64', BigInt64Array.from(ids, BigInt), shape);
  const attention_mask = new Tensor('int64', new BigInt64Array(ids.length).fill(1n), shape);
  const result = await model({input_ids, attention_mask});
  try {
    const {logits} = result;
    const frame = denoise(ids, offset, logits.data, logits.dims[2], id => tokenizer.decode([id]));
    run.left--;
    if ((run.left * PER_PASS) % BLOCK === 0) {
      const raw = tokenizer.decode(Array.from(ids.subarray(offset, ids.length - run.left * PER_PASS)));
      if (!run.left || END_MARKER.test(raw)) {
        frame.answer = answerText(raw);
        frame.ended = run.left > 0;
        run = null;
      }
    }
    postMessage({type: 'frame', frame});
  } finally {
    for (const t of Object.values(result)) t.dispose?.();
    input_ids.dispose();
    attention_mask.dispose();
  }
}

// A pass only starts on request. Pausing the timeline pauses computation.
self.onmessage = async ({data}) => {
  try {
    if (data.type === 'start') {
      await load();
      start(data.prompt, data.size);
    } else if (data.type === 'next' && run) {
      await next();
    }
  } catch (err) {
    console.error(err);
    postMessage({type: 'error', phase: model ? 'inference' : 'loading'});
  }
};
