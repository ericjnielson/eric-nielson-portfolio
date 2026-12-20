# Text Diffusion Lab

Open `/diffusion-lab` from the portfolio’s Projects list. The lab uses a real masked language model to predict missing words in English text. It runs in a browser worker. The site serves the model as a static file and receives no sentence data.

## Try it

1. Enter a sentence and choose **Add noise**. The lab replaces one word at a time with a mask. Pause, drag the slider or click individual words to control what the model can see.
2. Select a mask to compare five likely words. **Fill with…** inserts one prediction. **Predict text** fills the current selection, then takes the most confident remaining guess on each pass.
3. Compare predictions with the original text. Restore the masks and choose a different starting position to see whether the order matters.
4. Enter a blank using three underscores, or choose **Predict the next word** after typing a phrase. These blanks have no original answer and do not count toward the match score.

For example, the opening sentence gives these results with the bundled model. Each prediction becomes context for the next one.

| Visible input | Top prediction | Probability |
| --- | --- | ---: |
| She opened the ___ and stepped ___ the room. | door | 88.8% |
| She opened the door and stepped ___ the room. | into | 76.0% |

Change “the” before the first blank to “her” and inspect that blank again. The model now favors “eyes”.

## How the calculation works

**Forward masking.** The lab shuffles the positions of the original words once and hides the first *k* of *N*. This makes the slider reversible. The fraction hidden is *k/N*. With a uniform shuffle, that is also a word’s marginal chance of being hidden. Explicit blanks, handpicked masks and the starting examples are deliberate selections. Numbers and punctuation remain visible. See [Zheng et al., section 3.1](https://arxiv.org/pdf/2409.02908#page=4).

**Prediction.** Before inference, every hidden word is replaced with a single null, regardless of its length or spelling. The worker uses uncased WordPiece for visible text and one BERT mask token per null. BERT scores possible tokens in both left and right context. We restrict output to the 21,745 standalone vocabulary entries matching `^[a-z]+$`. Softmax normalizes the scores across that entire set, including the words outside the top five.

$$
P(w_i \mid x_{\rm visible}) = \frac{\exp(z_i)}{\sum_{j \in V} \exp(z_j)}
$$

**Iterative filling.** After each prediction the worker scores the remaining masks from scratch. Matching uses the original text only for evaluation and ignores case. Full masking removes nearly all context and can produce repetitive sequences. Uncommon names, contractions and words that require multiple tokens may be impossible to recover exactly.

This is a teaching example of [masked diffusion](https://arxiv.org/abs/2406.07524) with a pretrained [BERT masked language model](https://aclanthology.org/N19-1423/) as the denoiser. The deterministic one-word updates illustrate [confidence-based decoding](https://arxiv.org/pdf/2502.09992#page=5). BERT Mini was not trained with a diffusion objective. Dragging the slider backward restores the input. Only prediction controls use the model to fill blanks.

## Model and attribution

[Google BERT Mini](https://huggingface.co/google/bert_uncased_L-4_H-256_A-4/tree/387825ce42dbb39b87911cdf8e383ee3b25184f8) has four encoder layers, four attention heads and hidden size 256. The model and vocabulary are distributed under the [Apache 2.0 license](../static/bert-LICENSE.txt). The upstream PyTorch checkpoint SHA-256 is `01671831dfec6818302153919efbfd6ee4ad91dd9fba7f3649bdd6cb7b0f16e4`.

The lab’s modified [bundle](../static/bert-mini-v1.bin) omits the pooler and next-sentence classifier. Each matrix row uses signed 8-bit values with a floating-point scale equal to its maximum absolute value divided by 127. Biases and layer normalization parameters remain 32-bit floats. The decoder shares the input token embeddings. The unmodified vocabulary, provenance and shapes are in the bundle header. The distributed file is 11,796,016 bytes. There is no runtime model service or API key.

## Run locally

With Python 3.11 or 3.12 at the repository root, run these commands to serve the lab through `main.py` without starting the other models.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install flask flask-cors python-dotenv
.venv/bin/python -m flask --app main:app run --port 5193
```

Open [the local lab](http://127.0.0.1:5193/diffusion-lab). The full application also registers the route in `app.py`.

Run `node --test tests/text-*.test.mjs` with Node 20 or newer. The tests exercise masking, the tokenizer, numerical stability, hidden answers, the bundled transformer and reference probabilities. No npm packages are required.
