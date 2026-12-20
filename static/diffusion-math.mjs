export const STEPS = 1000;

// A simplified cosine schedule with alpha-bar = cos²(angle).
export function weights(step) {
  if (step <= 0) return { signal: 1, noise: 0 };
  if (step >= STEPS) return { signal: 0, noise: 1 };
  const angle = Math.PI * step / (2 * STEPS);
  return { signal: Math.cos(angle), noise: Math.sin(angle) };
}

export function mixPixel(clean, epsilon, { signal, noise }) {
  return signal * clean + noise * epsilon;
}

export function gaussianField(length, seed) {
  // Shift Mulberry32 samples by half a bin so log() never receives zero.
  let state = seed >>> 0;
  function uniform() {
    state = (state + 0x6d2b79f5) >>> 0;
    let x = Math.imul(state ^ (state >>> 15), state | 1);
    x ^= x + Math.imul(x ^ (x >>> 7), x | 61);
    return (((x ^ (x >>> 14)) >>> 0) + 0.5) / 2 ** 32;
  }

  // Box-Muller produces two independent standard normal samples per pair.
  const field = new Float32Array(length);
  for (let i = 0; i < length; i += 2) {
    const radius = Math.sqrt(-2 * Math.log(uniform()));
    const angle = 2 * Math.PI * uniform();
    field[i] = radius * Math.cos(angle);
    if (i + 1 < length) field[i + 1] = radius * Math.sin(angle);
  }
  return field;
}
