import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { loadModel } from '../static/text-model.mjs';

const bytes = readFileSync(new URL('../static/bert-mini-v1.bin', import.meta.url));
const predict = loadModel(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
const sentence = ['She opened the ', null, ' and stepped ', null, ' the room.'];

function checkDistribution({ top, other }) {
  assert.equal(top.length, 5);
  const probabilities = top.map(item => item.probability);
  assert.ok([...probabilities, other].every(p => p > 0 && p < 1));
  assert.ok(Math.abs(probabilities.reduce((sum, p) => sum + p, other) - 1) < 1e-12);
}

test('bundled BERT Mini matches reference scores for both blanks', () => {
  const rows = predict(sentence);
  assert.deepEqual(rows.map(row => row.index), [1, 3]);
  // NumPy reference with signed int8 row quantization and float64 softmax
  // over the standalone English vocabulary.
  const reference = [
    { words: ['door', 'doors', 'room', 'doorway', 'window'], logit: 17.712191, probability: 0.88755849 },
    { words: ['into', 'across', 'toward', 'to', 'through'], logit: 19.556179, probability: 0.76482782 },
  ];
  rows.forEach((row, i) => {
    checkDistribution(row);
    assert.deepEqual(row.top.map(item => item.word), reference[i].words);
    assert.ok(Math.abs(row.top[0].logit - reference[i].logit) < 1e-4);
    assert.ok(Math.abs(row.top[0].probability - reference[i].probability) < 1e-5);
  });
});

test('changing one visible word changes the prediction without affecting later runs', () => {
  const original = predict(sentence);
  const changed = predict(['She opened her ', ...sentence.slice(1)]);
  assert.equal(changed[0].top[0].word, 'eyes');
  assert.deepEqual(predict(sentence), original);
});

test('fully masked input produces a broad distribution for each blank', () => {
  const rows = predict([null, null, null, null]);
  assert.deepEqual(rows.map(row => row.index), [0, 1, 2, 3]);
  for (const row of rows) {
    checkDistribution(row);
    assert.ok(row.other > 0.9);
  }
});
