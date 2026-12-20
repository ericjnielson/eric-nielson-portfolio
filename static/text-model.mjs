import { createBert } from './text-bert.mjs';
import { createPredictor } from './text-predict.mjs';

// BERT Mini (Google, Apache 2.0). The bundle contains a length-prefixed
// JSON header, then float vectors and int8 matrices with float row scales.
export function loadModel(buffer) {
  const length = new DataView(buffer).getUint32(0, true);
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, length)));
  if (header.version !== 1 || header.vocab.length !== 30522) throw new Error('Unexpected model version.');
  let offset = length + 4;
  const tensors = {};
  for (const [name, [rows, cols]] of Object.entries(header.shapes)) {
    const values = new Float32Array(buffer, offset, rows);
    offset += rows * 4;
    if (!cols) {
      tensors[name] = values;
      continue;
    }
    const quantized = new Int8Array(buffer, offset, rows * cols);
    offset += quantized.byteLength;
    const matrix = new Float32Array(quantized.length);
    for (let i = 0, k = 0; i < rows; i++) {
      const scale = values[i];
      for (let j = 0; j < cols; j++, k++) matrix[k] = scale * quantized[k];
    }
    tensors[name] = matrix;
  }
  if (offset !== buffer.byteLength) throw new Error('Invalid model size.');
  return createPredictor(header.vocab, createBert(tensors, header.heads));
}
