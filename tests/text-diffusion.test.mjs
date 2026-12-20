import assert from 'node:assert/strict';
import test from 'node:test';
import { Sentence } from '../static/text-diffusion.mjs';

test('masking is nested and reversible, leaving numbers and punctuation visible', () => {
  const s = new Sentence('The United States Air Force was founded in 1947.');
  assert.equal(s.order.length, 8);
  for (let k = 0; k <= s.order.length; k++) {
    const previous = [...s.masked];
    s.setNoise(k);
    assert.equal(s.masked.size, k);
    assert.ok(previous.every(i => s.masked.has(i)));
    assert.ok(s.context().join('').endsWith('1947.'));
  }
  s.setNoise(0);
  assert.equal(s.context().join(''), 'The United States Air Force was founded in 1947.');
});

test('hidden answers cannot affect model input, regardless of spelling or length', () => {
  const left = new Sentence('She opened the door and stepped into the room.', [4, 7]);
  const right = new Sentence('She opened the refrigerator and stepped outside the room.', [4, 7]);
  assert.deepEqual(left.context(), right.context());
  assert.deepEqual(left.context(), new Sentence('She opened the ___ and stepped [MASK] the room.').context());
});

test('a wrong prediction, not the original answer, becomes visible context', () => {
  const s = new Sentence('My cat loves ___!', [2]);
  const before = s.context();
  s.fill({index:s.slots[1], top:[{word:'dog', probability:0.2}]});
  assert.equal(s.context().join(''), 'My dog loves !');
  assert.equal(s.history[0].original, 'cat');
  assert.equal(s.hiddenWords, 0);
  s.fill({index:s.gaps[0], top:[{word:'running', probability:0.1}]});
  assert.equal(s.history[1].original, null);
  assert.equal(s.context().join(''), 'My dog loves running!');
  s.restore();
  assert.deepEqual(s.context(), before);
  s.setNoise(0);
  assert.equal(s.masked.size, 1);
  assert.equal(s.context().join(''), 'My cat loves !');
});
