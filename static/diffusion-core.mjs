// Greedy masked diffusion with a fixed two-token schedule for easy comparison.
export const MASK = 16;
export const VOCAB = 64402;
export const BLOCK = 16;
export const PER_PASS = 2;

export function promptText(prompt) {
  return `[Question]\n${prompt.trim()}\n[/Question]\n\n[Answer]\n`;
}

export const END_MARKER = /\[\/Answer\]|\[Question\]|\[SYS\]|<\|im_end\|>/;

export function answerText(raw) {
  return raw.split(END_MARKER, 1)[0]
    .replaceAll('<|pad|>', '').trim();
}

// Only the first 64,402 ids belong to this tokenizer. Exclude the input mask
// too, so every accepted prediction actually replaces a mask. Retain PAD/EOS.
export function score(logits, decode, vocab = VOCAB) {
  if (logits.length < vocab) throw new Error('Incomplete logit row');
  const best = [];
  for (let id = 0; id < vocab; id++) {
    if (id === MASK) continue;
    const z = logits[id];
    if (!Number.isFinite(z)) throw new Error('Non-finite model score');
    if (best.length === 5 && z <= best[4].z) continue;
    let i = best.length;
    while (i > 0 && best[i - 1].z < z) i--;
    best.splice(i, 0, {id, z});
    if (best.length > 5) best.pop();
  }
  const max = best[0].z;
  let sum = 0;
  for (let id = 0; id < vocab; id++) {
    if (id !== MASK) sum += Math.exp(logits[id] - max);
  }
  return {sum, top: best.map(({id, z}) => ({
    id, z, token: decode(id), p: Math.exp(z - max) / sum
  }))};
}

// Rank before writing either token. Prefer different neighborhoods so that
// adjacent words can condition on each other on the following pass.
export function choose(rows) {
  const sorted = [...rows].sort((a, b) => b.top[0].p - a.top[0].p || a.slot - b.slot);
  const first = sorted[0];
  const second = sorted.find(r => Math.abs(r.slot - first.slot) > 1) || sorted[1];
  return [first, second].filter(Boolean).map(r => r.slot);
}

export function denoise(ids, offset, logits, stride, decode) {
  if (logits.length !== ids.length * stride) throw new Error('Unexpected model output');
  const start = ids.indexOf(MASK, offset);
  if (start === -1) throw new Error('No masks left');
  const block = Math.floor((start - offset) / BLOCK);
  const end = Math.min(ids.length, offset + (block + 1) * BLOCK);
  const rows = [];
  for (let i = start; i < end; i++) {
    if (ids[i] !== MASK) continue;
    const scores = score(logits.subarray(i * stride, (i + 1) * stride), decode);
    rows.push({slot: i - offset, ...scores});
  }
  const accepted = choose(rows);
  for (const slot of accepted) {
    ids[offset + slot] = rows.find(row => row.slot === slot).top[0].id;
  }
  return {block, rows, accepted};
}
