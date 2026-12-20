// Greedy WordPiece segmentation of one visible token. An unmatched suffix
// makes the whole token unknown, even if a valid prefix was found.
function wordPieces(token, ids) {
  const unknown = [ids.get('[UNK]')];
  if (token.length > 100) return unknown;
  const result = [];
  let start = 0;
  while (start < token.length) {
    let end = token.length;
    while (end > start) {
      const piece = (start ? '##' : '') + token.slice(start, end);
      if (ids.has(piece)) {
        result.push(ids.get(piece));
        break;
      }
      end--;
    }
    if (end === start) return unknown;
    start = end;
  }
  return result;
}

export function createPredictor(vocab, predict) {
  const ids = new Map();
  const candidates = [];
  vocab.forEach((word, i) => {
    ids.set(word, i);
    if (/^[a-z]+$/.test(word)) candidates.push(i);
  });

  function rank(logits, index) {
    // Keep only the five largest scores, but normalize over every eligible word.
    const best = [];
    for (const id of candidates) {
      if (best.length === 5 && logits[id] <= logits[best[4]]) continue;
      let slot = best.length;
      while (slot && logits[id] > logits[best[slot - 1]]) slot--;
      best.splice(slot, 0, id);
      if (best.length > 5) best.pop();
    }
    const max = logits[best[0]];
    let total = 0;
    for (const id of candidates) total += Math.exp(logits[id] - max);
    const top = best.map(id => ({
      word: vocab[id],
      probability: Math.exp(logits[id] - max) / total,
      logit: logits[id],
    }));
    const other = Math.max(0, 1 - top.reduce((sum, item) => sum + item.probability, 0));
    return { index, top, other };
  }

  return function predictWords(parts) {
    const input = [ids.get('[CLS]')];
    const positions = [];
    const indices = [];
    parts.forEach((part, index) => {
      // A blank is exactly one mask. The original word and length are unavailable.
      if (part === null) {
        positions.push(input.length);
        indices.push(index);
        input.push(ids.get('[MASK]'));
      } else {
        const text = part.toLowerCase().normalize('NFD').replace(/\p{Mn}/gu, '');
        for (const token of text.match(/[\p{L}\p{N}]+|[^\s]/gu) ?? []) {
          input.push(...wordPieces(token, ids));
        }
      }
    });
    if (!positions.length) return [];
    input.push(ids.get('[SEP]'));
    return predict(input, positions).map((logits, i) => rank(logits, indices[i]));
  };
}
