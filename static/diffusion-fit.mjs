import { mixPixel, weights } from './diffusion-math.mjs';

export const TRAIN_STEP = 650;
const level = weights(TRAIN_STEP);

function observe(clean, epsilon, width) {
  if (!Number.isInteger(width) || width < 1 || !clean.length ||
      clean.length % width || epsilon.length !== clean.length) {
    throw new RangeError('Expected matching, nonempty images with complete rows.');
  }
  return Float32Array.from(clean, (value, i) => mixPixel(value, epsilon[i], level));
}

// Average the other pixels in a 7×7 window, clipping at image edges.
function neighborMeans(noisy, width) {
  const height = noisy.length / width;
  const means = new Float32Array(noisy.length);
  for (let i = 0; i < noisy.length; i++) {
    const x = i % width;
    const y = Math.floor(i / width);
    const left = Math.max(0, x - 3);
    const right = Math.min(width - 1, x + 3);
    const top = Math.max(0, y - 3);
    const bottom = Math.min(height - 1, y + 3);
    let sum = 0;
    for (let row = top; row <= bottom; row++) {
      for (let col = left; col <= right; col++) sum += noisy[row * width + col];
    }
    const count = (right - left + 1) * (bottom - top + 1) - 1;
    means[i] = count ? (sum - noisy[i]) / count : 0;
  }
  return means;
}

export function fitDenoiser(clean, epsilon, width) {
  const noisy = observe(clean, epsilon, width);
  const means = neighborMeans(noisy, width);

  // Solve least squares for epsilon ≈ pixelWeight × x + neighborWeight × y.
  let xx = 0, xy = 0, yy = 0, xe = 0, ye = 0;
  for (let i = 0; i < noisy.length; i++) {
    const x = noisy[i];
    const y = means[i];
    xx += x * x;
    xy += x * y;
    yy += y * y;
    xe += x * epsilon[i];
    ye += y * epsilon[i];
  }
  const determinant = xx * yy - xy * xy;
  // A constant image or a lone pixel gives at most one independent feature.
  if (determinant <= 1e-12 * xx * yy) {
    return { pixelWeight: xx ? xe / xx : 0, neighborWeight: 0 };
  }
  return {
    pixelWeight: (xe * yy - ye * xy) / determinant,
    neighborWeight: (ye * xx - xe * xy) / determinant,
  };
}

export function evaluateDenoiser(model, clean, epsilon, width) {
  const noisy = observe(clean, epsilon, width);
  const means = neighborMeans(noisy, width);
  const estimate = new Float32Array(noisy.length);
  let baselineError = 0, noiseError = 0;
  for (let i = 0; i < noisy.length; i++) {
    const predicted = model.pixelWeight * noisy[i] + model.neighborWeight * means[i];
    estimate[i] = (noisy[i] - level.noise * predicted) / level.signal;
    baselineError += epsilon[i] ** 2;
    noiseError += (epsilon[i] - predicted) ** 2;
  }
  return {
    estimate,
    baselineMSE: baselineError / noisy.length,
    noiseMSE: noiseError / noisy.length,
  };
}
