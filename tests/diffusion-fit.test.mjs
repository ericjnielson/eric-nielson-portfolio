import assert from 'node:assert/strict';
import test from 'node:test';
import { gaussianField, weights } from '../static/diffusion-math.mjs';
import { TRAIN_STEP, fitDenoiser, evaluateDenoiser } from '../static/diffusion-fit.mjs';

// Two distinct words in a block font. Each cell occupies 12×12 pixels.
const width = 108;
function raster(rows) {
  const clean = new Float32Array(width * 84).fill(-1);
  rows.forEach((row, y) => {
    for (let x = 0; x < row.length; x++) {
      if (row[x] !== '#') continue;
      for (let r = 0; r < 12; r++) {
        const start = ((y + 1) * 12 + r) * width + (x + 1) * 12;
        clean.fill(1, start, start + 12);
      }
    }
  });
  return clean;
}

test('weights learned on HI reduce noise prediction error on LO with fresh noise', () => {
  const train = raster(['#.#.###', '#.#..#.', '###..#.', '#.#..#.', '#.#.###']);
  const testImage = raster(['#...###', '#...#.#', '#...#.#', '#...#.#', '###.###']);
  const model = fitDenoiser(train, gaussianField(train.length, 41), width);
  const noise = gaussianField(testImage.length, 99);
  const { estimate, baselineMSE, noiseMSE } = evaluateDenoiser(model, testImage, noise, width);
  assert.ok(estimate instanceof Float32Array);
  assert.equal(estimate.length, testImage.length);
  assert.ok(Math.abs(baselineMSE - 1) < 0.05);
  assert.ok(noiseMSE < 0.2 * baselineMSE);
  const cleanMSE = estimate.reduce((sum, x, i) => sum + (x - testImage[i]) ** 2, 0) / estimate.length;
  assert.ok(cleanMSE < 0.4);
});

test('the neighbor feature excludes the current pixel and clips at image edges', () => {
  const model = { pixelWeight: 0, neighborWeight: 1 };
  const { estimate } = evaluateDenoiser(model, [0, 0, 0], [0, 1, 0], 3);
  const { signal, noise } = weights(TRAIN_STEP);
  assert.ok(Math.abs(estimate[1] - noise / signal) < 1e-6);
  assert.ok(Math.abs(estimate[0] + noise ** 2 / (2 * signal)) < 1e-6);
});

test('identical observations yield the same estimate even if their true noise differs', () => {
  const model = { pixelWeight: 1, neighborWeight: -0.8 };
  const { signal, noise } = weights(TRAIN_STEP);
  const first = evaluateDenoiser(model, [1, -1], [0, 0], 2);
  const second = evaluateDenoiser(model, [0, 0], [signal / noise, -signal / noise], 2);
  assert.deepEqual(first.estimate, second.estimate);
  assert.notEqual(first.baselineMSE, second.baselineMSE);
});

test('single pixels and constant images yield finite fits and scores', () => {
  for (const values of [[0], [1], [1, 1, 1, 1]]) {
    const model = fitDenoiser(values, values, 1);
    const result = evaluateDenoiser(model, values, values, 1);
    assert.ok(result.estimate.every(Number.isFinite));
    assert.ok(Number.isFinite(result.noiseMSE));
  }
  assert.throws(() => fitDenoiser([], [], 0), RangeError);
});
