// A single decoder block with four features, two attention heads and one
// teaching vocabulary. Real spaces are part of the decoded tokens.
export const vocab = ['The', ' team', ' fans', ' will', ' win', ' cheer', ' lose', '.', '<end>'];

// Hand-set parameters for this teaching model.
// E and H store a row per token. The other matrices multiply from the right.
export const params = {
  E: [
    [0.1, -0.6, 0.7, -0.1],
    [1, 1, 0, 0.1],
    [-1, 1, 0, 0.1],
    [0, 0.1, 1, 0],
    [0.4, 0.1, 0.1, 1],
    [-0.4, 0.1, 0.1, 1],
    [0.5, 0.1, 0.1, 1],
    [0, -1, -0.2, 0.1],
    [-0.1, 0.2, -0.3, -0.5],
  ],
  Q: [
    [0.1, -0.1, 0.5, 0.2],
    [0.1, 0.1, -0.3, 0.4],
    [1, 0, 0.1, 0.6],
    [-0.1, 0.2, -0.5, 0.1],
  ],
  K: [
    [-0.1, 0.1, 0.3, 0.6],
    [0.5, 0.9, 0.1, -0.2],
    [0, 0.1, 0.5, 0.2],
    [0.1, -0.2, 0.3, -0.1],
  ],
  V: [
    [0.9, 0.1, 0, 0.2],
    [0.1, 0.3, 0.2, -0.1],
    [0, 0.1, 0.3, 0.1],
    [-0.1, 0, 0.1, 0.5],
  ],
  O: [
    [0.8, 0.1, -0.1, 0],
    [0, 0.6, 0.1, -0.1],
    [0.1, -0.1, 0.3, 0.1],
    [-0.1, 0.2, 0.1, 0.6],
  ],
  G: [
    [0.5, 0.1, 0.2, -0.1],
    [-0.2, 0.4, 0.1, 0.1],
    [0.2, -0.1, 0.5, 0.2],
    [0.1, 0.2, -0.2, 0.5],
  ],
  U: [
    [0.4, -0.2, 0.1, 0.2],
    [0.1, 0.3, 0.2, 0.1],
    [0.1, 0.1, 0.4, -0.1],
    [-0.1, 0.1, 0.1, 0.3],
  ],
  D: [
    [0.3, 0.1, -0.1, 0.1],
    [-0.2, 0.4, 0.1, -0.2],
    [0.1, 0.2, 0.3, -0.1],
    [0.1, -0.1, 0.1, 0.3],
  ],
  H: [
    [0.2, -0.2, -0.5, -0.1],
    [0.2, -1.9, 0.1, -0.1],
    [-0.2, -1.9, 0.1, -0.1],
    [0, 2, -1, -0.2],
    [0.9, 0, 1, 0],
    [-0.9, 0, 1, 0],
    [0.4, 0, 0.7, 0],
    [0, 0, -0.1, 1.8],
    [0, -2.2, -1, 0.3],
  ],
};

const merges = [
  'T h', 'Th e',
  '_ t', '_t e', '_te a', '_tea m',
  '_ f', '_f a', '_fa n', '_fan s',
  '_ w', '_w i', '_wi l', '_wil l',
];

// The toy BPE vocabulary covers just two prompts. Each trace entry shows one
// successful merge, with underscores for original spaces and spaces for splits.
export function tokenize(noun) {
  if (noun !== 'team' && noun !== 'fans') throw new RangeError('Choose team or fans.');
  let parts = ['The', '_' + noun, '_will'].map(word => [...word].join(' '));
  const stages = [parts];
  for (const pair of merges) {
    if (!parts.some(part => part.includes(pair))) continue;
    parts = parts.map(part => part.replace(pair, pair.replace(' ', '')));
    stages.push(parts);
  }
  const ids = parts.map(part => vocab.indexOf(part.replace('_', ' ')));
  return { ids, stages };
}

const sum = values => values.reduce((total, value) => total + value, 0);
const zip = (a, b, fn) => a.map((item, index) => fn(item, b[index]));
const multiply = (a, b) => zip(a, b, (x, y) => x * y);
const add = (a, b) => zip(a, b, (x, y) => x + y);
const dot = (a, b) => sum(multiply(a, b));
const transpose = matrix => matrix[0].map((_, i) => matrix.map(row => row[i]));
const argmax = row => row.indexOf(Math.max(...row));

function project(rows, matrix) {
  const columns = transpose(matrix);
  return rows.map(row => columns.map(column => dot(row, column)));
}

function normalize(row) {
  const rms = Math.sqrt(dot(row, row) / row.length + 1e-5);
  return row.map(x => x / rms);
}

export function softmax(scores) {
  const max = Math.max(...scores);
  const weights = scores.map(score => Math.exp(score - max));
  const total = sum(weights);
  return weights.map(weight => weight / total);
}

// Each two-dimensional head has one rotary pair at one radian per position.
function rotate(row, position) {
  const c = Math.cos(position);
  const s = Math.sin(position);
  const pair = (x, y) => [x * c - y * s, x * s + y * c];
  return [...pair(row[0], row[1]), ...pair(row[2], row[3])];
}

function attention(queries, keys, values, start) {
  const pair = row => row.slice(start, start + 2);
  const raw = queries.map(q => keys.map(k => dot(pair(q), pair(k))));
  const scores = raw.map(row => row.map(score => score / Math.sqrt(2)));
  // Future keys are excluded from the denominator. Keep explicit zeros for display.
  const weights = scores.map((row, i) => [
    ...softmax(row.slice(0, i + 1)),
    ...Array(row.length - i - 1).fill(0),
  ]);
  const context = project(weights, values.map(pair));
  return { raw, scores, weights, context };
}

// Preserve the intermediate matrices so every view can inspect
// the same forward pass. Rows represent token positions.
export function forward(ids, W = params) {
  const X = ids.map(id => W.E[id]);
  const N = X.map(normalize);
  const Q = project(N, W.Q);
  const K = project(N, W.K);
  const V = project(N, W.V);
  const QR = Q.map(rotate);
  const KR = K.map(rotate);
  const heads = [0, 2].map(start => attention(QR, KR, V, start));
  const C = zip(heads[0].context, heads[1].context, (a, b) => [...a, ...b]);
  const O = project(C, W.O);
  const R = zip(X, O, add);

  // A gated feed-forward layer followed by a second residual connection.
  const M = R.map(normalize);
  const G = project(M, W.G);
  const U = project(M, W.U);
  const S = G.map(row => row.map(x => x / (1 + Math.exp(-x))));
  const Z = zip(S, U, multiply);
  const D = project(Z, W.D);
  const Y = zip(R, D, add);
  const F = Y.map(normalize);
  const logits = F.map(row => W.H.map(weights => dot(row, weights)));
  const probs = logits.map(softmax);
  const greedy = probs.map(argmax);
  return { ids, X, N, Q, K, V, QR, KR, heads, C, O, R, M, G, U, S, Z, D, Y, F, logits, probs, greedy };
}

export function predict(subject, W = params) {
  const ids = [0, subject, 3];
  const first = forward(ids, W);
  const second = forward([...ids, first.greedy.at(-1)], W);
  return { first, second };
}

// Draw from half-open intervals in descending probability order, breaking
// ties by token ID. Return the distribution in vocabulary order.
export function sample(logits, temperature = 1, topK = logits.length, topP = 0.9, draw = 0.68) {
  if (!(temperature > 0 && Number.isFinite(temperature)) ||
      !(Number.isInteger(topK) && topK >= 1 && topK <= logits.length) ||
      !(topP > 0 && topP <= 1 && draw >= 0 && draw < 1)) {
    throw new RangeError('Invalid sampling controls.');
  }
  const scaled = softmax(logits.map(score => score / temperature));
  const ranked = scaled.map((p, id) => ({ p, id }))
    .sort((a, b) => b.p - a.p || a.id - b.id)
    .slice(0, topK);
  const topMass = sum(ranked.map(token => token.p));
  let mass = 0;
  const kept = [];
  for (const { p, id } of ranked) {
    if (topP < 1 && mass >= topP) break;
    kept.push({ id, p: p / topMass });
    mass += p / topMass;
  }
  const probs = Array(logits.length).fill(0);
  for (const item of kept) probs[item.id] = item.p / mass;
  let cumulative = 0;
  for (const { id } of kept) {
    cumulative += probs[id];
    if (draw < cumulative) return { probs, id };
  }
  // The final cumulative sum can fall just short of 1 in floating point.
  return { probs, id: kept.at(-1).id };
}

// Take a single cross-entropy gradient step on the output weights only.
// The next interaction always starts from the same original parameters.
export function train(f, target, rate = 0.15) {
  const hidden = f.F.at(-1);
  const before = f.probs.at(-1);
  const gradients = before.map((p, id) =>
    hidden.map(feature => (p - Number(id === target)) * feature)
  );
  const weights = params.H.map((row, id) =>
    row.map((weight, j) => weight - rate * gradients[id][j])
  );
  const probs = softmax(weights.map(row => dot(hidden, row)));
  const loss = -Math.log(before[target]);
  const afterLoss = -Math.log(probs[target]);
  return { loss, afterLoss, probs, gradients, weights };
}
