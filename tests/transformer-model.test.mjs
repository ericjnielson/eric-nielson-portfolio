// Run with node --test tests/transformer-model.test.mjs from the site root.
import test from 'node:test';
import assert from 'node:assert/strict';
import {
  forward, params, predict, sample, softmax, tokenize, train, vocab,
} from '../static/transformer-model.mjs';

function close(actual, expected, tolerance = 1e-12) {
  assert.ok(Math.abs(actual - expected) <= tolerance, actual + ' differs from ' + expected);
}

function compareRow(actual, expected) {
  assert.equal(actual.length, expected.length);
  expected.forEach((value, i) => close(actual[i], value));
}

test('each active merge removes one boundary and preserves the original text', () => {
  for (const noun of ['team', 'fans']) {
    const { ids, stages } = tokenize(noun);
    const text = 'The ' + noun + ' will';
    assert.deepEqual(ids, [0, noun === 'team' ? 1 : 2, 3]);
    assert.equal(ids.map(id => vocab[id]).join(''), text);
    assert.equal(stages.length, 11);
    stages.forEach((parts, i) => {
      assert.equal(parts.length, 3);
      assert.equal(parts.join(' ').split(' ').length, 13 - i);
      assert.equal(parts.join('').replaceAll(' ', '').replaceAll('_', ' '), text);
    });
    assert.deepEqual(stages.at(-1), ['The', '_' + noun, '_will']);
  }
  assert.throws(() => tokenize('club'), RangeError);
});

test('team results match the reference values before rounding', () => {
  const { first: f, second } = predict(1);
  // Attention, residual and feed-forward gate.
  compareRow(f.heads[0].weights[2], [0.045969376092666, 0.835659135566389, 0.118371488340945]);
  close(f.heads[0].weights[2][1] * f.V[1][0], 1.167056832647374);
  close(f.C[2][0], 1.173355123576273);
  compareRow(f.F[2], [1.257142190953, 0.736779393644019, 1.365605398727501, 0.108732446068141]);
  // Logits and probabilities on successive decoding passes.
  compareRow(f.probs[2], [
    0.026349628981460, 0.017086564698222, 0.010333960299780,
    0.051793490655291, 0.577143507977019, 0.060053450412440,
    0.204350822403563, 0.050411304322813, 0.002477270249412,
  ]);
  close(second.probs[3][7], 0.694764978614612);
  close(forward([...second.ids, 7]).probs[4][8], 0.540277165160741);
});

test('a noun change reverses the value sign and preferred verb', () => {
  const { first } = predict(2);
  close(first.heads[0].weights[2][1], 0.817578817133103);
  close(first.heads[0].weights[2][1] * first.V[1][0], -0.934205232011381);
  close(first.probs[2][5], 0.616652171023241);
  for (const [noun, verb] of [[1, 4], [2, 5]]) {
    const { first, second } = predict(noun);
    assert.equal(first.greedy.at(-1), verb);
    assert.equal(second.greedy.at(-1), 7);
    assert.equal(forward([...second.ids, 7]).greedy.at(-1), 8);
  }
});

test('both heads preserve prefix outputs and give future tokens zero attention', () => {
  const sequence = forward([0, 2, 3, 5, 7]);
  sequence.ids.forEach((_, i) => {
    const prefix = forward(sequence.ids.slice(0, i + 1));
    compareRow(sequence.probs[i], prefix.probs[i]);
    for (const head of sequence.heads) {
      close(head.weights[i].reduce((a, b) => a + b, 0), 1);
      assert.ok(head.weights[i].slice(i + 1).every(p => p === 0));
    }
  });
});

test('softmax handles large offsets and sampling matches the reference distribution', () => {
  compareRow(softmax([1000, 1000]), [0.5, 0.5]);
  const { first } = predict(1);
  const { probs, id } = sample(first.logits[2], 1, 9, 0.9, 0.68);
  compareRow(probs, [
    0, 0, 0, 0.054880370114986, 0.611541120833968, 0.063632621466883,
    0.216530081771264, 0.053415805812898, 0,
  ]);
  assert.equal(id, 6);
  assert.equal(sample(predict(2).first.logits[2]).id, 4);
  assert.equal(sample(first.logits[2], 3, 1, 1, 0.9999).id, 4);
});

test('top p acts on the renormalized top k and interval boundaries belong to the next ID', () => {
  const tied = Array(9).fill(0);
  compareRow(sample(tied, 1, 2, 0.5, 0.8).probs, [1, 0, 0, 0, 0, 0, 0, 0, 0]);
  assert.equal(sample(tied, 1, 2, 1, 0.5).id, 1);
  assert.equal(sample(tied, 1, 2, 1, 0).id, 0);
  assert.throws(() => sample(tied, 0), RangeError);
});

test('the update matches the expected loss and leaves the initial weights intact', () => {
  const { first } = predict(1);
  const original = params.H.map(row => row.slice());
  const result = train(first, 4, 0.15);
  // Initial loss and the result of one update.
  close(result.loss, 0.549664329399937);
  close(result.gradients[4][0], -0.531590736840470);
  close(result.weights[4][0], 0.979738610526071);
  close(result.probs[4], 0.654064003647883);
  close(result.afterLoss, 0.424550067408375);
  compareRow(train(first, 4, 0).probs, first.probs[2]);
  assert.deepEqual(params.H, original);
});

test('central differences verify all output gradients for each prompt and target', () => {
  const h = 1e-5;
  for (const noun of [1, 2]) {
    const { first } = predict(noun);
    for (const target of [4, 5, 6]) {
      const { gradients } = train(first, target);
      gradients.forEach((row, i) => row.forEach((gradient, j) => {
        function lossAt(delta) {
          const H = params.H.map(weights => weights.slice());
          H[i][j] += delta;
          return -Math.log(forward(first.ids, { ...params, H }).probs[2][target]);
        }
        close(gradient, (lossAt(h) - lossAt(-h)) / (2 * h), 1e-8);
      }));
    }
  }
});
