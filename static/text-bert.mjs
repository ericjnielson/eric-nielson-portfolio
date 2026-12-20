// Single-sequence BERT inference. Rows are token vectors; PyTorch weights are
// flattened [output, input]. No padding, dropout, pooling or causal masking.
function linear(rows, weight, bias) {
  return rows.map((input) => {
    const output = new Float32Array(bias.length);
    let k = 0;
    for (let i = 0; i < output.length; i++) {
      let sum = bias[i];
      // All hidden and feed-forward widths in these checkpoints divide by four.
      for (let j = 0; j < input.length; j += 4, k += 4) {
        sum += input[j] * weight[k] + input[j + 1] * weight[k + 1]
          + input[j + 2] * weight[k + 2] + input[j + 3] * weight[k + 3];
      }
      output[i] = sum;
    }
    return output;
  });
}

function gelu(rows) {
  // GELU(x) = x Φ(x), with the Abramowitz and Stegun 7.1.26 approximation to erf.
  for (const row of rows) {
    for (let i = 0; i < row.length; i++) {
      const x = row[i];
      const t = 1 / (1 + 0.3275911 * Math.abs(x) * Math.SQRT1_2);
      const tail = 0.5 * Math.exp(-0.5 * x * x) * t * (0.254829592 + t * (-0.284496736
        + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
      row[i] = x * (x < 0 ? tail : 1 - tail);
    }
  }
  return rows;
}

function attention(queries, keys, values, heads) {
  const width = queries[0].length / heads;
  const scale = 1 / Math.sqrt(width);
  const scores = new Float64Array(keys.length);
  return queries.map((query) => {
    const context = new Float32Array(query.length);
    for (let start = 0; start < query.length; start += width) {
      const end = start + width;
      let max = -Infinity;
      for (let i = 0; i < keys.length; i++) {
        let dot = 0;
        for (let j = start; j < end; j++) dot += query[j] * keys[i][j];
        scores[i] = dot * scale;
        max = Math.max(max, scores[i]);
      }
      // Subtract the largest logit before exponentiating for numerical stability.
      let total = 0;
      for (let i = 0; i < keys.length; i++) {
        scores[i] = Math.exp(scores[i] - max);
        total += scores[i];
      }
      for (let j = start; j < end; j++) {
        let sum = 0;
        for (let i = 0; i < values.length; i++) sum += scores[i] * values[i][j];
        context[j] = sum / total;
      }
    }
    return context;
  });
}

export function createBert(tensors, heads) {
  const words = tensors['bert.embeddings.word_embeddings.weight'];
  const types = tensors['bert.embeddings.token_type_embeddings.weight'];
  const offsets = tensors['bert.embeddings.position_embeddings.weight'];
  const size = tensors['bert.embeddings.LayerNorm.weight'].length;
  const bias = tensors['cls.predictions.bias'];
  if (!Number.isInteger(heads) || heads < 1 || size % heads || size % 4 || words.length !== bias.length * size) {
    throw new RangeError('Invalid BERT dimensions.');
  }
  const layers = [];
  while (tensors[`bert.encoder.layer.${layers.length}.attention.self.query.weight`]) {
    layers.push(`bert.encoder.layer.${layers.length}`);
  }

  function dense(rows, name) {
    return linear(rows, tensors[name + '.weight'], tensors[name + '.bias']);
  }

  function normalize(rows, name, residual) {
    const gain = tensors[name + '.LayerNorm.weight'];
    const shift = tensors[name + '.LayerNorm.bias'];
    for (let i = 0; i < rows.length; i++) {
      const row = rows[i];
      let mean = 0;
      for (let j = 0; j < size; j++) {
        if (residual) row[j] += residual[i][j];
        mean += row[j];
      }
      mean /= size;
      let variance = 0;
      for (let j = 0; j < size; j++) variance += (row[j] - mean) ** 2;
      const invStd = 1 / Math.sqrt(variance / size + 1e-12);
      for (let j = 0; j < size; j++) row[j] = (row[j] - mean) * invStd * gain[j] + shift[j];
    }
    return rows;
  }

  return function predict(ids, positions) {
    if (!positions.length) return [];
    if (ids.length * size > offsets.length || positions.some((i) => !Number.isInteger(i) || i < 0 || i >= ids.length)) {
      throw new RangeError('Invalid BERT position.');
    }
    const embeddings = Array.from(ids, (id, i) => {
      if (!Number.isInteger(id) || id < 0 || id >= bias.length) throw new RangeError('Invalid BERT token.');
      const row = new Float32Array(size);
      for (let j = 0; j < size; j++) row[j] = words[id * size + j] + types[j] + offsets[i * size + j];
      return row;
    });
    let hidden = normalize(embeddings, 'bert.embeddings');
    for (const layer of layers) {
      const query = dense(hidden, layer + '.attention.self.query');
      const key = dense(hidden, layer + '.attention.self.key');
      const value = dense(hidden, layer + '.attention.self.value');
      const context = attention(query, key, value, heads);
      const output = layer + '.attention.output';
      const attended = normalize(dense(context, output + '.dense'), output, hidden);
      const expanded = gelu(dense(attended, layer + '.intermediate.dense'));
      hidden = normalize(dense(expanded, layer + '.output.dense'), layer + '.output', attended);
    }

    // Only requested positions need the full vocabulary projection.
    const masked = Array.from(positions, (i) => hidden[i]);
    const transform = 'cls.predictions.transform';
    const features = normalize(gelu(dense(masked, transform + '.dense')), transform);
    return linear(features, words, bias);
  };
}
