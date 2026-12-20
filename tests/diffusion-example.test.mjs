import test from 'node:test';
import assert from 'node:assert/strict';
import example from '../static/diffusion-example.mjs';
import {BLOCK, MASK, PER_PASS, VOCAB, choose, answerText} from '../static/diffusion-core.mjs';

test('the recorded run can be reconstructed with the live sampler and displayed math', () => {
  const slots = Array(example.size).fill(null);
  assert.equal(example.frames.length * PER_PASS, example.size);
  for (const [step, frame] of example.frames.entries()) {
    const start = Math.floor(step * PER_PASS / BLOCK) * BLOCK;
    const remaining = slots.flatMap((v, i) => v === null && i >= start && i < start + BLOCK ? [i] : []);
    assert.deepEqual(frame.rows.map(row => row.slot), remaining);
    assert.deepEqual(frame.accepted, choose(frame.rows));
    for (const {top, sum} of frame.rows) {
      assert.equal(top.length, 5);
      assert.ok(sum >= 1);
      assert.ok(top.reduce((p, token) => p + token.p, 0) <= 1 + 1e-10);
      for (const [i, {p, z, id}] of top.entries()) {
        assert.ok(id < VOCAB && id !== MASK);
        if (i) assert.ok(p <= top[i - 1].p);
        assert.ok(Math.abs(p - Math.exp(z - top[0].z) / sum) < 1e-12);
      }
    }
    for (const slot of frame.accepted) {
      slots[slot] = frame.rows.find(r => r.slot === slot).top[0].token;
    }
  }
  assert.equal(answerText(slots.join('')), example.frames.at(-1).answer);
});
