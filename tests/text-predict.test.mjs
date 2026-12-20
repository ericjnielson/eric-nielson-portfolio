import assert from 'node:assert/strict';
import test from 'node:test';
import { createPredictor } from '../static/text-predict.mjs';

const vocab = [
  ...Array(100).fill('[unused]'), '[UNK]', '[CLS]', '[SEP]', '[MASK]',
  'she', 'open', '##ed', 'door', 'into', 'the', 'room', '.', '42', 'cafe', "'", 's', '-', '##s',
];

test('visible words use uncased WordPiece and mask indices map back to input parts', () => {
  const predictWords = createPredictor(vocab, (ids, positions) => {
    assert.deepEqual(ids, [101, 104, 105, 106, 109, 103, 103, 109, 110, 111, 102]);
    assert.deepEqual(positions, [5, 6]);
    return [107, 108].map(id => {
      const logits = new Float32Array(vocab.length);
      logits[id] = 8;
      return logits;
    });
  });
  const rows = predictWords(['She', ' ', 'OPENED', ' the ', null, ' ', null, ' the room.']);
  assert.deepEqual(rows.map(r => [r.index, r.top[0].word]), [[4, 'door'], [6, 'into']]);
});

test('apostrophes, accents, hyphens, numbers and unknown suffixes', () => {
  const predictWords = createPredictor(vocab, (ids, positions) => {
    assert.deepEqual(ids, [101, 113, 114, 115, 116, 107, 117, 112, 100, 103, 102]);
    assert.deepEqual(positions, [9]);
    return [new Float32Array(vocab.length)];
  });
  predictWords(["Café's-doors", ' 42 ', 'openxyz', null]);
});

test('a mask hides even the original word length and subword count', () => {
  const calls = [];
  const predictWords = createPredictor(vocab, (ids, positions) => {
    calls.push({ids, positions});
    return [new Float32Array(vocab.length)];
  });
  for (const original of ['s', 'opened', 'unrecognizable']) {
    const parts = ['She', ' ', original, '.'];
    parts[2] = null;
    predictWords(parts);
  }
  for (const call of calls) assert.deepEqual(call, {ids: [101, 104, 103, 111, 102], positions: [2]});
  assert.deepEqual(predictWords(['She opened the door.']), []);
  assert.equal(calls.length, 3);
});

test('top five and remaining mass use stable softmax over standalone letter words', () => {
  const logits = new Float32Array(vocab.length).fill(9000);
  const words = ['into', 'room', 'open', 'she', 'cafe', 'the', 'door', 's'];
  words.forEach((word, i) => { logits[vocab.indexOf(word)] = 1000 - i; });
  const [row] = createPredictor(vocab, () => [logits])([null]);
  const total = words.reduce((sum, _, i) => sum + Math.exp(-i), 0);
  assert.deepEqual(row.top.map(item => item.word), words.slice(0, 5));
  row.top.forEach(({logit, probability}, i) => {
    assert.equal(logit, 1000 - i);
    assert.ok(Math.abs(probability - Math.exp(-i) / total) < 1e-12);
  });
  assert.ok(Math.abs(row.other - (Math.exp(-5) + Math.exp(-6) + Math.exp(-7)) / total) < 1e-12);
});
