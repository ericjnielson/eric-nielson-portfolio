# Text Diffusion Lab

The portfolio links to `/diffusion-lab`. Enter a prompt and choose **Generate**. The prompt remains fixed and every answer position begins as a mask. Pause, move one step at a time, or use the slider to review earlier passes. Select a position in the strip under the answer to inspect its scores.

**Play from noise** replays an actual recorded run. This path works without the model download. Editing the prompt or length clears that example. A failed live run reports an error and offers a retry.

## A real run

The recorded prompt is “Why is the sky blue? Answer in one sentence.” The first few positions changed as follows.

| Pass | Beginning of the response | New positions | Masks left |
| --- | --- | --- | --- |
| 0 | □ □ □ □ □ □ □ □ □ □ □ | None | 32 |
| 1 | The □ is □ □ □ □ □ □ □ □ | 1, 3 | 30 |
| 2 | The sky is blue □ □ □ □ □ □ □ | 2, 4 | 28 |
| 3 | The sky is blue because □ □ □ □ □ the | 5, 11 | 26 |
| 4 | The sky is blue because sunlight □ □ scattered □ the | 6, 9 | 24 |

At position 6 the leading prediction changed from “to” on pass 3 to “sunlight” on pass 4. The new context changed the scores. The model can use context to the left and right of a mask.

## Model and math

The worker loads [Liquid AI’s instruction-tuned masked diffusion model](https://huggingface.co/LiquidAI/LFM2.5-Encoder-350M-Diffusion) through [q8 ONNX export by kucukkanat](https://huggingface.co/kucukkanat/LFM2.5-Encoder-350M-Diffusion-ONNX/tree/ef1849c795f2187d2c456d0741a3c00e619fd3f1). See the [LFM Open License](https://huggingface.co/LiquidAI/LFM2.5-Encoder-350M-Diffusion/blob/main/LICENSE). The repository contains the sampler, display code and a small recorded trace. The weights stay on Hugging Face.

1. The tokenizer wraps the user text in the checkpoint’s question and answer template. The worker appends 16, 32 or 64 copies of mask ID 16. This initial uncertainty is the discrete noise. Choosing the same prompt and length is usually deterministic.
2. A bidirectional forward pass covers the full prompt and answer. The sampler considers open positions in the first unfinished block of 16. At each one it excludes the mask and the untrained alignment rows above ID 64,401. The other 64,401 IDs include punctuation, formatting and padding.
3. For one position let `m = max(z)`, where `z` is its vector of allowed logits. Compute `Z = Σⱼ exp(zⱼ − m)`, then `pᵢ = exp(zᵢ − m) / Z`. The largest weight is 1, so the top token has probability `1 / Z`. For “sunlight” at step 4, `Z ≈ 2.42931`, giving about 41.2%. The five displayed probabilities and the remainder use the full denominator.
4. Rank positions by their best token probability. Keep the winner and the best nonadjacent position, falling back to a neighbor when necessary. Both guesses use the same model pass. The fixed pair schedule is a teaching choice inspired by the [export’s block sampler](https://github.com/kucukkanat/lfm-encoders). It makes each pass comparable and can yield different text from the upstream defaults.
5. Recompute scores using the new tokens. The displayed noise fraction is the number of masks divided by the original response capacity. Once a block is complete, stop if the decoded prefix contains an end marker. The final answer hides padding and text from the first end marker onward. The map preserves those decisions. Later unused slots remain masked.

The browser records every scored position’s five leading candidates, raw scores, softmax denominator and the positions selected at each step. Rewinding shows earlier states of that run. Confidence measures the model’s preference for a token. A confident answer can still be wrong. Short answers may repeat words, contain mistakes or end abruptly at the length limit.

## Deployment

Both Flask entry points render the same Jinja template. The existing GitHub workflow deploys the portfolio to Cloud Run on pushes to `main`. No new Python inference dependency, API key, GPU service or model file in the Docker image is needed for this lab.

For a static host such as GitHub Pages, build a standalone page from the repository root in an environment with Python 3 and Jinja2.

```sh
python3 scripts/build_diffusion_lab.py dist/diffusion-lab/index.html
```

Publish the resulting directory under the desired project path. The single HTML file embeds the example, UI, fonts, worker and sampler. Navigation points back to the portfolio. This build command has no deployment side effects.

Live inference uses Transformers.js 4.3.2 and ONNX Runtime Web in a single-threaded WebAssembly worker. The browser fetches runtime files from jsDelivr and the tokenizer and model from Hugging Face when **Generate** is pressed. The model file is 423,745,989 bytes. Budget about 430 MB for the model and tokenizer plus runtime assets. Browsers may cache files. A desktop browser with several GB of available memory is recommended. The prompt is passed to the worker on the visitor’s device. The lab does not send it to an inference API. A restrictive content security policy must permit these downloads, workers and WebAssembly. The single-file export also uses inline, blob and data resources.

## Verification

```sh
node --test tests/diffusion-*.test.mjs
python3 -m unittest discover -s tests
```

For a browser smoke test, replay the example with the network disabled. Check the numbers in the table above and inspect the softmax breakdown. With networking enabled, generate a different response, pause after one step, advance and rewind. Stop an active pass and verify no additional tokens appear. A short prompt such as “What is the capital of France?” can end before the selected response capacity.
