import test from 'node:test';
import assert from 'node:assert/strict';
import {
  BLOCK, MASK, PER_PASS, VOCAB, answerText, choose, denoise, promptText, score
} from '../static/diffusion-core.mjs';

const stride = 65536;
const decode = id => `token ${id}`;

test('the instruction template ends at the answer boundary', () => {
  assert.equal(promptText('  Name a planet.\n'), '[Question]\nName a planet.\n[/Question]\n\n[Answer]\n');
});

test('answer decoding removes padding and stops at the first role or end marker', () => {
  for (const marker of ['[/Answer]', '[Question]', '[SYS]', '<|im_end|>']) {
    assert.equal(answerText(` Mars.<|pad|>\n${marker} extra text [/Answer]`), 'Mars.');
  }
  assert.equal(answerText('  1 + 1 = 2  '), '1 + 1 = 2');
  assert.equal(answerText('<|pad|><|im_end|>'), '');
});

test('softmax covers all eligible ids, excludes mask and alignment, and is shift invariant', () => {
  assert.equal(VOCAB, 64402);
  assert.equal(MASK, 16);
  // Exactly one eligible token has four extra logit units. The others tie.
  const expected = 1 + (VOCAB - 2) * Math.exp(-4);
  for (const shift of [-10000, 10000]) {
    const logits = new Float32Array(stride).fill(shift);
    logits[VOCAB - 1] += 4;
    logits[MASK] = logits[VOCAB] = shift + 100;
    const {sum, top} = score(logits, decode);
    assert.ok(Math.abs(sum - expected) < 1e-8);
    assert.deepEqual(top.map(t => t.id), [VOCAB - 1, 0, 1, 2, 3]);
    for (const t of top) {
      assert.equal(t.token, decode(t.id));
      assert.equal(t.z, logits[t.id]);
      assert.ok(Math.abs(t.p - Math.exp(t.z - shift - 4) / expected) < 1e-13);
    }
  }
});

test('selection prefers separated slots, breaks ties by position, and can finish adjacent pairs', () => {
  const row = (slot, p) => ({slot, top: [{p}]});
  const rows = [row(6, .4), row(4, .9), row(3, .9), row(2, .8)];
  assert.deepEqual(choose(rows), [3, 6]);
  assert.deepEqual(choose(rows.slice(1, 3)), [3, 4]);
  assert.deepEqual(choose(rows.slice(0, 1)), [6]);
  assert.deepEqual(rows.map(r => r.slot), [6, 4, 3, 2]);
});

test('each pass scores only unresolved slots in the active block and preserves the prompt', () => {
  assert.equal(BLOCK, 16);
  assert.equal(PER_PASS, 2);
  const prefix = [1, MASK, 580];
  const offset = prefix.length;
  const ids = new Int32Array(offset + 32).fill(MASK);
  ids.set(prefix);
  const logits = new Float32Array(ids.length * stride);
  const open = new Set(Array.from({length: 32}, (_, i) => i));
  for (let pass = 0; pass < 16; pass++) {
    logits.fill(0);
    // Vary the best token every pass. Later slots have higher confidence,
    // including those in the next block that must still wait.
    for (const slot of open) logits[(offset + slot) * stride + 100 + pass] = slot + 1;
    const before = ids.slice();
    const frame = denoise(ids, offset, logits, stride, decode);
    const block = Math.floor(pass / 8);
    assert.equal(frame.block, block);
    assert.deepEqual(frame.rows.map(r => r.slot), [...open].filter(i => Math.floor(i / 16) === block));
    assert.equal(frame.accepted.length, 2);
    if (pass === 0) assert.deepEqual(frame.accepted, [15, 13]);
    for (const slot of frame.accepted) {
      assert.ok(open.delete(slot));
      before[offset + slot] = 100 + pass;
    }
    assert.deepEqual(ids, before);
  }
  assert.equal(open.size, 0);
  assert.throws(() => denoise(ids, offset, logits, stride, decode), /No masks/);
});

test('malformed model output fails before any token is accepted', () => {
  const ids = Int32Array.of(MASK, MASK);
  const logits = new Float32Array(2 * stride);
  logits[stride + 1] = NaN;
  assert.throws(() => denoise(ids, 0, logits, stride, decode), /Non-finite/);
  assert.throws(() => denoise(ids, 0, logits.subarray(1), stride, decode), /Unexpected/);
  assert.throws(() => score(logits.subarray(0, VOCAB - 1), decode), /Incomplete/);
  assert.deepEqual(ids, Int32Array.of(MASK, MASK));
});
