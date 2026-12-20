import { loadModel } from './text-model.mjs';

let predictWords;
self.onmessage = async ({ data }) => {
  try {
    if (data.init) {
      const response = await fetch(new URL('./bert-mini-v1.bin', import.meta.url));
      if (!response.ok) throw new Error('Model download failed.');
      predictWords = loadModel(await response.arrayBuffer());
      self.postMessage({ ready: true });
      return;
    }
    // The main thread sends only visible context and nulls for hidden words.
    self.postMessage({ id: data.id, rows: predictWords(data.parts) });
  } catch (error) {
    self.postMessage({ error: error.message });
  }
};
