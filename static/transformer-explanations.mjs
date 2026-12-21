import { params, tokenize, vocab } from './transformer-model.mjs';

// Render only vocabulary labels and calculated numbers. The end marker is a
// control token, so it needs a readable label in the HTML explanations.
const label = id => id === 8 ? 'end marker' : vocab[id].trim();
const num = (value, places = 3) => value.toFixed(places).replace('-', '−');
const pct = value => `${num(value * 100, 1)}%`;
const vec = row => `[${row.map(x => num(x)).join(', ')}]`;
const total = values => values.reduce((a, b) => a + b, 0);
const terms = values => values.map((x, i) =>
  i === 0 ? num(x) : `${x < 0 ? '−' : '+'} ${num(Math.abs(x))}`
).join(' ');

function tokens({ f }) {
  const noun = label(f.ids[1]);
  const { stages } = tokenize(noun);
  const count = stages[0].join(' ').split(' ').length;
  return {
    title: 'How does text become numbers?',
    intuition: `<p>A <b>token</b> is a piece of text. Here, each word fits in one token. A longer word might need several.</p>
      <p>Watch the letters join. The underscore marks a space, so the model can reconstruct “The ${noun} will” exactly.</p>`,
    math: `<p>Byte-pair encoding joins neighboring pieces in a fixed order. Each merge replaces two pieces with one.</p>
      <code>pieces left = starting count − merges</code>
      <p>Then look up each piece in the vocabulary. Its ID is its row number, counting from zero.</p>`,
    calculation: `<p>Count the two spaces as characters.</p>
      <code>${stages[0].map(s => s.split(' ').length).join(' + ')} = ${count} characters<br>${count} − ${stages.length - 1} merges = ${f.ids.length} tokens</code>
      <p>Read the matching IDs in order.</p>
      <code>${stages.at(-1).join(' · ')}<br>→ [${f.ids.join(', ')}]</code>`,
    handoff: 'Each ID selects a row of numbers in the embedding table.',
  };
}

function embeddings({ f }) {
  const x = f.X[1];
  const size = Math.sqrt(total(x.map(value => value ** 2)) / x.length + 1e-5);
  return {
    title: 'What does an ID point to?',
    intuition: `<p>An <b>embedding</b> gives each token a list of features. This plot shows three of the four numbers the model uses.</p>
      <p>Switch between “team” and “fans”. Only their first feature changes sign. These values are handpicked so you can trace that change. Larger models learn their embeddings during training.</p>`,
    math: `<p>RMSNorm keeps feature sizes comparable. Square the four entries of the embedding x, average them and take a square root.</p>
      <code>r = √(Σ xᵢ² ÷ 4 + 0.00001)<br>scaled feature = xᵢ ÷ r</code>
      <p>The tiny extra term prevents division by zero.</p>`,
    calculation: `<p>Look up “${label(f.ids[1])}” at ID ${f.ids[1]}.</p>
      <code>x = [${x.join(', ')}]</code>
      <code>r = √(${total(x.map(v => v * v))} ÷ 4 + 0.00001) ≈ ${num(size, 4)}</code>
      <p>Scale the first feature.</p>
      <code>${x[0]} ÷ ${num(size, 4)} ≈ ${num(f.N[1][0])}</code>`,
    handoff: 'Three sets of weights turn each scaled row into a query, a key and a value.',
  };
}

function position({ f }) {
  return {
    title: 'How does word order count?',
    intuition: `<p>A <b>query</b> describes what a word looks for. A <b>key</b> describes how another word can match it. A <b>value</b> carries the information to pass along.</p>
      <p>Rotary position encoding (RoPE) turns queries and keys by different angles. Their match now depends on the distance between words.</p>`,
    math: `<p>Multiply the scaled row n by three weight matrices.</p>
      <code>q = nW<sub>Q</sub>  k = nW<sub>K</sub>  v = nW<sub>V</sub></code>
      <p>Rotate each query and key pair (x, y) by θ. Here θ is one radian per position, starting at zero.</p>
      <code>x′ = x cos θ − y sin θ<br>y′ = x sin θ + y cos θ</code>`,
    calculation: `<p>Head A at full rotation. The query for “will” turns two radians.</p>
      <code>${vec(f.Q[2].slice(0, 2))} → ${vec(f.QR[2].slice(0, 2))}</code>
      <p>The key for “${label(f.ids[1])}” turns one radian.</p>
      <code>${vec(f.K[1].slice(0, 2))} → ${vec(f.KR[1].slice(0, 2))}</code>
      <code>Relative angle added = 2 − 1 = 1 rad</code>`,
    handoff: 'Attention compares the rotated pairs and keeps the values unrotated.',
  };
}

function attention({ f, head }) {
  const { scores, weights, raw } = f.heads[head];
  const amount = weights[2][1];
  const value = f.V[1][2 * head];
  const name = head === 0 ? 'A' : 'B';
  const strongest = weights[2].indexOf(Math.max(...weights[2]));
  return {
    title: 'Where does “will” look?',
    intuition: `<p>Head ${name} gives the largest share to <b>“${label(f.ids[strongest])}”</b>. The other head uses a different pair of features and can favor a different word.</p>
      <p>A share controls how much of a value enters the mix. Even a large share can lower the result if the value is negative.</p>`,
    math: `<p>Multiply matching query and key entries, add and divide by √2 for two features. Block future positions. Softmax turns the remaining scores into shares that sum to one.</p>
      <code>score = (q · k) ÷ √2<br>shareᵢ = exp(scoreᵢ) ÷ Σ exp(scores)</code>
      <p>Multiply each share by its value and sum the contributions.</p>`,
    calculation: `<p>Head ${name} matches “will” to “${label(f.ids[1])}”.</p>
      <code>${num(raw[2][1])} ÷ √2 ≈ ${num(scores[2][1])}<br>exp(${num(scores[2][1])}) ÷ ${num(total(scores[2].map(Math.exp)))} ≈ ${pct(amount)}</code>
      <p>The noun contributes this much to the head’s first feature.</p>
      <code>${pct(amount)} × (${num(value)}) ≈ ${num(amount * value)}</code>`,
    handoff: 'The two heads supply two numbers each. Put all four in one row.',
  };
}

function matrix({ f, coord }) {
  const column = params.O.map(row => row[coord]);
  const products = column.map((weight, i) => weight * f.C[2][i]);
  return {
    title: 'How do the heads combine?',
    intuition: `<p>Each output feature gets its own column of weights. Multiply each number from the two heads by the weight opposite it, then add the four products.</p>
      <p>That sum is a change to the original feature. Adding the original back is called a <b>residual connection</b>.</p>`,
    math: `<p>Let c hold the four head outputs and W the mixing matrix. For column j, sum over all four inputs i.</p>
      <code>changeⱼ = Σ cᵢ × Wᵢⱼ<br>resultⱼ = originalⱼ + changeⱼ</code>
      <p>Repeat for every column. The model can compute all four results in parallel.</p>`,
    calculation: `<p>For “will”, use column ${coord + 1}.</p>
      <code>Inputs ${vec(f.C[2])}<br>Weights [${column.join(', ')}]</code>
      <p>Add the products, then add back the original feature.</p>
      <code>${terms(products)} ≈ ${num(f.O[2][coord])}<br>${terms([f.X[2][coord], f.O[2][coord]])} ≈ ${num(f.R[2][coord])}</code>`,
    handoff: 'The updated row for “will” now carries information from the earlier words.',
  };
}

function network({ f }) {
  const [g, u, s, z, change, original, result] = [f.G, f.U, f.S, f.Z, f.D, f.R, f.Y].map(row => row[2][0]);
  return {
    title: 'What gets through the gate?',
    intuition: `<p>Attention mixes information across words. This network works on each word separately. One set of weights creates a signal and another sets a <b>gate</b> that controls the signal’s strength and sign.</p>
      <p>Watch how the four signals change before the network mixes them back into the row.</p>`,
    math: `<p>SwiGLU projects a normalized row into gate inputs g and signals u. Apply SiLU to each gate input, then multiply matching entries.</p>
      <code>SiLU(g) = g ÷ (1 + exp(−g))<br>zᵢ = SiLU(gᵢ) × uᵢ</code>
      <p>Project z back to four features, add the incoming row and normalize again.</p>`,
    calculation: `<p>First gate for “will”.</p>
      <code>SiLU(${num(g)}) ≈ ${num(s)}<br>${num(s)} × (${num(u)}) ≈ ${num(z)}</code>
      <p>Mix all four gated signals. Add the first change, then divide by the new row size.</p>
      <code>${terms([original, change])} ≈ ${num(result)}<br>${num(result)} ÷ ${num(Math.sqrt(total(f.Y[2].map(x => x * x)) / 4 + 1e-5))} ≈ ${num(f.F[2][0])}</code>`,
    handoff: 'The four final features for “will” score every token in the vocabulary.',
  };
}

function probabilities({ f, focus }) {
  const scores = f.logits[2];
  const max = Math.max(...scores);
  const weights = scores.map(x => Math.exp(x - max));
  const products = params.H[focus].map((w, i) => w * f.F[2][i]);
  return {
    title: 'How likely is each word?',
    intuition: `<p>A raw score, or <b>logit</b>, measures how well a token fits. Softmax converts all nine scores into probabilities. “${label(f.greedy[2])}” leads at ${pct(Math.max(...f.probs[2]))}.</p>
      <p>These percentages describe what the model might write next. They say nothing about the actual outcome of a game.</p>`,
    math: `<p>Take the dot product of the final features h and each candidate’s weights w. Subtract the largest score m before exponentiating to keep the numbers small.</p>
      <code>scoreᵢ = h · wᵢ<br>aᵢ = exp(scoreᵢ − m)<br>P(i) = aᵢ ÷ Σ aⱼ</code>
      <p>All nine tokens share the same denominator.</p>`,
    calculation: `<p>Add the four products for “${label(focus)}”.</p>
      <code>${terms(products)} ≈ ${num(scores[focus])}</code>
      <p>Subtract the maximum, exponentiate and divide by the sum across all nine tokens.</p>
      <code>exp(${num(scores[focus])} − ${num(max)}) ≈ ${num(weights[focus], 4)}<br>${num(weights[focus], 4)} ÷ ${num(total(weights), 4)} ≈ ${pct(f.probs[2][focus])}</code>`,
    handoff: 'The decoder uses this distribution to choose the next token.',
  };
}

function generation({ f, second, third, mode, sample, temp, k, topP, draw }) {
  const handoff = 'Training goes back to the original prediction and compares it with a known answer.';
  if (mode === 'sample') {
    const { id, probs } = sample;
    const before = total(probs.filter((p, i) => p > probs[id] || (p === probs[id] && i < id)));
    return {
      title: 'Why can the answer vary?',
      intuition: `<p>Sampling gives each remaining token a slice of the interval from zero to one. A larger probability gets a wider slice.</p>
        <p>This one draw lands on <b>“${label(id)}”</b>. Moving the draw can change the answer without changing any weights.</p>`,
      math: `<p>Divide logits by temperature T before softmax. Keep the top k tokens and rescale. Then keep the shortest ranked list reaching the top-p cutoff and rescale again.</p>
        <code>scaled score = score ÷ T<br>pick if lower ≤ draw &lt; upper</code>
        <p>Each upper bound is the running sum of the remaining probabilities.</p>`,
      calculation: `<p>Scale the score for “${label(id)}”. Keep up to ${k} token${k===1?'':'s'}, then filter at ${pct(topP)}.</p>
        <code>${num(f.logits[2][id])} ÷ ${num(temp, 2)} ≈ ${num(f.logits[2][id] / temp)}<br>Filtered share ≈ ${pct(probs[id])}</code>
        <p>The draw lands in this interval, shown with rounded bounds.</p>
        <code>[${num(before, 5)}, ${num(before + probs[id], 5)})<br>${num(draw, 4)} → ${label(id)}</code>`,
      handoff,
    };
  }
  const path = [f, second, third].map(pass => pass.probs.at(-1)[pass.greedy.at(-1)]);
  return {
    title: 'When does the model stop?',
    intuition: `<p>Greedy decoding takes the most likely token on each pass. Once the model writes <b>“${label(f.greedy[2])}”</b>, that word becomes part of the next prompt.</p>
      <p>The next pass picks a period. On the third pass, an end marker tells the model to stop without printing another word.</p>`,
    math: `<p>Greedy decoding picks the largest probability. To measure how likely the whole path is under the original distribution, multiply its conditional probabilities.</p>
      <code>P(a, b, c) = P(a) × P(b | a) × P(c | a, b)</code>
      <p>Each factor also depends on the initial prompt. The end marker counts as token c.</p>`,
    calculation: `<p>Original model probabilities for the verb, period and end marker.</p>
      <code>${pct(path[0])} × ${pct(path[1])} ≈ ${pct(path[0] * path[1])}<br>${pct(path[0] * path[1])} × ${pct(path[2])} ≈ ${pct(path[0] * path[1] * path[2])}</code>
      <p>That is the path’s probability under unfiltered sampling. Greedy decoding always takes this path here.</p>`,
    handoff,
  };
}

function learning({ f, target, rate, training }) {
  const p = f.probs[2][target];
  const gradient = training.gradients[target][0];
  return {
    title: 'How does the model learn?',
    intuition: `<p>Suppose the next word in a training example was <b>“${label(target)}”</b>. A low probability for that word means a higher penalty, called loss.</p>
      <p>Backpropagation measures how each weight affects the loss. Here we adjust only the 36 output weights and score the same example again.</p>`,
    math: `<p>For each token, let p be its probability and y be 1 for the target or 0 otherwise. Multiply the score error by the matching feature h.</p>
      <code>loss = −ln P(target)<br>gradient = (p − y) × h<br>new weight = weight − rate × gradient</code>
      <p>The learning rate controls the step size.</p>`,
    calculation: `<p>Trace the first weight for “${label(target)}”.</p>
      <code>−ln(${num(p, 4)}) ≈ ${num(training.loss)}<br>(${num(p, 4)} − 1) × (${num(f.F[2][0])}) ≈ ${num(gradient)}</code>
      <code>${num(params.H[target][0])} − ${num(rate, 3)} × (${num(gradient)}) ≈ ${num(training.weights[target][0])}</code>
      <p>After the full update, loss is ${num(training.afterLoss)}.</p>`,
    handoff: 'This single example leaves the original weights intact for your next experiment.',
  };
}

const explanations = [tokens, embeddings, position, attention, matrix, network, probabilities, generation, learning];

export function explain(model) {
  return explanations[model.step](model);
}
