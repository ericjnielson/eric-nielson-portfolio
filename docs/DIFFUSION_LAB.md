# Text Diffusion Lab

Visit `/diffusion-lab` and select **Play from noise** for a recorded run. For live inference, enter a short question and select **Generate**. The browser sends the prompt and response length to the portfolio and receives the model’s decisions as a stream. The model stays on Cloud Run.

## What happens on each step

The recorded example uses “Describe a quiet forest in one sentence.” Here are the first eleven positions of its 32-token answer.

| Pass | Beginning of the answer | New positions | Masks left |
| --- | --- | --- | --- |
| 0 | □ □ □ □ □ □ □ □ □ □ □ | None | 32 |
| 1 | A □ □ is □ □ □ □ □ □ □ | 1, 4 | 30 |
| 2 | A □ forest is a □ □ □ □ □ □ | 3, 5 | 28 |
| 3 | A quiet forest is a place □ □ □ □ □ | 2, 6 | 26 |
| 4 | A quiet forest is a place where □ □ □ peace | 7, 11 | 24 |

1. The server wraps the prompt in the model’s question and answer template. It leaves the prompt intact and appends 16, 32 or 64 masks. A token can be a word, part of a word, punctuation or formatting.
2. Each pass reads both sides of every gap. The sampler examines the remaining masks in the first unfinished block of 16. It drops mask ID 16 and untrained rows above ID 64,401. This leaves 64,401 possible tokens, including padding.
3. For each position, let `m = max(z)` for its allowed raw scores. Compute `Z = Σⱼ exp(zⱼ − m)`, then `pᵢ = exp(zᵢ − m) / Z`. For the leading token the numerator is 1. In pass 4, position 7, the model gives “where” a probability of `1 / 2.08477 ≈ 48.0%`. The denominator includes all allowed tokens. The interface displays the five leaders and combines the rest.
4. Keep the highest-confidence token and the best token at least two positions away. If only adjacent positions remain, keep both. These two decisions use the same forward pass. We chose a fixed pair schedule for the lab based on the [ONNX export’s block sampler](https://github.com/kucukkanat/lfm-encoders). Recompute the remaining predictions using the new context.
5. Stop when the entire prefix through an end marker is known or the answer reaches capacity. Positions after the end can remain masked. The final answer hides padding and end markers. The token strip preserves the decisions, including formatting.

Pause freezes the current view while the remaining steps arrive. Rewind, select a token, or expand the softmax calculation to inspect any received step. Stop closes the client stream. A pass already in progress can finish before the server detects a disconnect. The model can repeat itself, end early or give incorrect answers. Confidence describes token preference.

## Deployment and resource use

Both Flask entry points register `POST /diffusion-lab/generate`. The existing [Cloud Build trigger](DEPLOYMENT.md) handles pushes to `main`. The root Dockerfile packages the model for Cloud Run. The GitHub Actions workflow is a manual fallback. This feature uses the existing CPU service. It requires no additional inference credentials or GPU.

- A separate build stage runs `scripts/fetch_diffusion_model.py`. It downloads the [q8 ONNX checkpoint](https://huggingface.co/kucukkanat/LFM2.5-Encoder-350M-Diffusion-ONNX/tree/ef1849c795f2187d2c456d0741a3c00e619fd3f1), tokenizer and [LFM Open License](https://huggingface.co/LiquidAI/LFM2.5-Encoder-350M-Diffusion/blob/main/LICENSE) for [Liquid AI’s instruction-tuned model](https://huggingface.co/LiquidAI/LFM2.5-Encoder-350M-Diffusion). It checks the pinned file sizes and SHA-256 digests and installs about 429 MB under `/opt/diffusion-model`, outside the web root. Keep these assets out of Git. The build needs access to Hugging Face and its file delivery hosts. The running service reads the packaged files.
- The final image runs `python -m scripts.check_diffusion_model` during the build. On a new service instance the first live request initializes one cached ONNX Runtime CPU session. The first visitor may see a startup delay. Eventlet runs each pass in its native thread pool and flushes each message. Other portfolio routes remain available.
- A request contains JSON such as `{"prompt":"Name a planet.","size":16}`. The response uses newline-delimited JSON with `starting`, `ready`, then `frame` messages. The last frame includes `answer`. A stream error has type `error`. For each scored position the server sends five token IDs, strings, logits, probabilities and a softmax denominator. The wire format counts slots from zero. The interface counts from one.
- The handler accepts at most 4 KiB of JSON, 240 prompt characters, 160 input tokens including the template, and 64 answer slots. It checks a 90-second time budget between passes. Each process allows one active run and 12 starts per rolling minute. A busy instance returns HTTP 429 and a retry interval. These per-instance limits do not cap total spend across instances. Monitor CPU, memory, latency and billing in Cloud Run.
- Live prompts go to the server. The application keeps the prompt in request memory, omits prompt text from its own logs and sets `Cache-Control: no-store` on the stream. Avoid sensitive inputs. The recorded example works without submitting anything. The approved cross-origin browser client is `https://ericjnielson.github.io`. CORS is a browser control. The endpoint is public.

## Verification and static export

From the repository root in a Python 3.11+ environment with the project dependencies installed, run the test suite. The unit tests work without the weights.

```sh
python3 -m unittest discover -s tests
```

To test the real model outside Docker, choose a directory outside the repository and run the following commands. The first fetch requires about 429 MB.

```sh
export DIFFUSION_MODEL_DIR="$(mktemp -d)"
python3 scripts/fetch_diffusion_model.py "$DIFFUSION_MODEL_DIR"
python3 -m scripts.check_diffusion_model
```

Run the portfolio with the same environment variable. Press **Generate** on a new prompt and confirm that the browser receives incremental frames from one POST. Check a slot, pause, rewind, stop, then retry. Compare the network panel with the recorded example, which requires no POST. To deliberately replace the example, run `python3 scripts/record_diffusion_example.py` and review the new answer and numerical examples. Different CPU kernels can change close predictions.

For a GitHub Pages project, run `python3 scripts/build_diffusion_lab.py dist/diffusion-lab/index.html`. The single file includes the UI, fonts and recording. Hosting it on the approved Pages origin enables **Generate** after the Cloud Run endpoint is deployed. Opening the file directly provides recorded playback only.
