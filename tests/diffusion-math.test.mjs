import assert from 'node:assert/strict';
import test from 'node:test';
import { STEPS, weights, mixPixel, gaussianField } from '../static/diffusion-math.mjs';

test('the endpoints are exactly the clean pixel and the noise draw', () => {
  assert.deepEqual(weights(0), { signal: 1, noise: 0 });
  assert.deepEqual(weights(STEPS), { signal: 0, noise: 1 });
  assert.equal(mixPixel(-1, 2.5, weights(0)), -1);
  assert.equal(mixPixel(-1, 2.5, weights(STEPS)), 2.5);
});

test('the squared weights sum to one and the curves cross halfway', () => {
  for (let t = 0; t <= STEPS; t++) {
    const { signal, noise } = weights(t);
    assert.ok(Math.abs(signal ** 2 + noise ** 2 - 1) < 1e-12);
    if (t < STEPS / 2) assert.ok(signal > noise);
    if (t > STEPS / 2) assert.ok(noise > signal);
  }
  const { signal, noise } = weights(STEPS / 2);
  assert.ok(Math.abs(signal - Math.SQRT1_2) < 1e-12);
  assert.ok(Math.abs(noise - Math.SQRT1_2) < 1e-12);
});

test('the raw weighted sum can exceed the display range', () => {
  const result = mixPixel(1, 2, weights(STEPS / 2));
  assert.ok(Math.abs(result - 3 * Math.SQRT1_2) < 1e-12);
});

test('the same seed reproduces the same field, even with odd lengths or seed zero', () => {
  const field = gaussianField(7, 0);
  assert.ok(field instanceof Float32Array);
  assert.equal(field.length, 7);
  assert.deepEqual(field, gaussianField(8, 0).slice(0, 7));
  assert.notDeepEqual(field, gaussianField(7, 1));
});

test('seeded samples have approximately zero mean and unit variance', () => {
  const field = gaussianField(100000, 0);
  const mean = field.reduce((sum, x) => sum + x, 0) / field.length;
  const variance = field.reduce((sum, x) => sum + (x - mean) ** 2, 0) / field.length;
  assert.ok(Math.abs(mean) < 0.02);
  assert.ok(Math.abs(variance - 1) < 0.02);
});
