# Text Diffusion Lab

Open `/diffusion-lab`. Select **Play from start** to replay the recorded example without submitting a prompt. For a new run, choose 16, 32 or 64 tokens per model and press **Generate both**. Turn off **Compare models** and press **Generate** to run diffusion alone.

## One prompt, two ways to write

The [recording](../static/diffusion-example.mjs) gives each model up to 32 tokens for “Write a short poem about a quiet forest in two lines.” The table shows the first eight diffusion positions and the autoregressive prefix. Each □ represents a mask. The comma and line break share position 8 on the left.

| Pass | Masked diffusion | New positions | Autoregressive |
| --- | --- | --- | --- |
| 0 | □ □ □ □ □ □ □ □ | None | Empty |
| 1 | In □ □ □ □ □ □, | 1, 8 | Sh |
| 2 | In the □ where □ □ □, | 4, 2 | Shadows |
| 3 | In the shadows where □ □ □, | 9, 3 | Shadows dance |
| 4 | In the shadows where the □ □, | 10, 5 | Shadows dance softly |
| 5 | In the shadows where the trees □, | 11, 6 | Shadows dance softly, |
| 6 | In the shadows where the trees hide, | 16, 7 | Shadows dance softly, wh |

**Diffusion** sees both sides of each gap. In the first unfinished block of 16 positions, the sampler keeps the most confident prediction and the best prediction at least two positions away when possible. It then scores the remaining masks again. On pass 4, eight positions have been filled and 24 of 32 remain masked (75%). The model finishes on pass 12 after resolving the text through its end marker. The final answer hides padding and formatting.

**Autoregression** appends the most likely next token. The first two passes combine “Sh” and “adows” into a word. On pass 4, LFM2 uses 40 formatted prompt tokens and three answer tokens to predict “ softly”. The model picks its stop token on pass 24.

Both models receive the same user text. LFM2-700M also receives “You are a helpful assistant. Reply directly in one brief sentence.” This helps short answers fit the token limit and can affect the response to requests for multiple lines. Its formatted prompt count includes this instruction, the beginning-of-text token and chat delimiters.

| Diffusion answer | Autoregressive answer |
| --- | --- |
| In the shadows where the trees hide,<br>A quiet forest secrets deep and dreams. | Shadows dance softly, whispers of the trees,<br>In the quiet forest, secrets softly seep. |

## Compare generation times

**Synchronized** pairs each active model’s next pass, with adjustable playback speed. **Real time** places each pass on a shared clock as soon as that model finishes it. Toggle between the two views during generation, while paused or on replay. Both use the same responses and scores from a single request. In real time, the arrows move by one completion and the slider visits each event in order.

In the recorded poem, the first second covers seven diffusion passes and eighteen autoregressive passes. Diffusion made fewer passes and took longer on this run.

| Recorded on a shared CPU | First pass | Total time | Passes | Stop condition |
| --- | ---: | ---: | ---: | --- |
| LFM2.5 diffusion | 145 ms | 1.58 s | 12 | End marker |
| LFM2-700M | 201 ms | 1.26 s | 24 | End marker |

The server starts a shared monotonic clock after the requested models load and tokenize the prompt. Each model works independently. The clock includes inference, token selection and scheduling through the latest completed pass. It excludes model setup and network delivery. A first diffusion pass can produce scattered tokens before a sentence is readable.

These times describe one local run. LFM2-700M uses up to four CPU threads per operation and diffusion uses one. Different model sizes, instructions, answer lengths, tokenizers, hardware and CPU contention also affect the results. The recorded example keeps its original timings on every device. Live network delays or a busy browser can cause several updates to appear together. Replay uses the measured timestamps, and you can inspect each individual pass with the arrows.

## Inspect a decision

Pause, select a bar under either answer and expand **Show the softmax calculation**. For raw scores `z`, let `m = max(z)`. Compute `Z = Σⱼ exp(zⱼ − m)` and `pᵢ = exp(zᵢ − m) / Z`. The top token has weight 1. The five displayed candidates share a denominator with every other allowed token.

| Pass 4 | Top token | Probability |
| --- | --- | --- |
| Diffusion, position 10 | quiet | 1 / 2.39201 ≈ 41.8% |
| Autoregressive, position 4 | softly | 1 / 3.60328 ≈ 27.8% |

Diffusion scores 64,401 choices after excluding the mask and alignment rows. LFM2-700M scores all 64,400 vocabulary entries, excluding alignment rows. Confidence describes a token choice within one vocabulary. Either model can repeat itself, make factual mistakes or run out of space mid-sentence.

## Loading both models

Opening the hosted lab sends one `POST /diffusion-lab/warmup` with the empty JSON object `{}`. It sends no prompt, generates no text and uses no generation quota. The browser stays interactive while the server opens both cached model sessions. **Models ready** appears when the server returns `{"ready":true}`. Opening the exported file directly skips this request.

Visitors can submit immediately. On the same server process, a prompt shares any setup already underway. If setup fails, the server pauses automatic retries for 30 seconds. Submitting a prompt can still load the models immediately.

Cold visits use Cloud Run CPU even when the visitor only plays the example. There are no periodic requests to keep the server running. A prompt can still wait if setup is incomplete, the instance has shut down or Cloud Run sends it to another instance.

## Streaming API

Both Flask entry points accept `POST /diffusion-lab/generate` with a JSON body.

```json
{"prompt":"Write a short poem about a quiet forest in two lines.","size":32,"mode":"compare","timed":true}
```

- The newline-delimited JSON stream begins with `starting` and `ready`. The latter contains the formatted prompt lengths `offset` and `autoregressiveOffset`.
- With `timed: true`, each message carries one new pass in either `frame` (diffusion) or `autoregressive`. In a comparison the other field is `null`. Each populated frame includes `elapsedMs` measured at pass completion, `accepted` positions and scored `rows` with the top five token IDs, strings, logits, probabilities and denominator `sum`. Positions start at zero on the wire and one in the UI.
- Each model supplies `answer` on its last pass. The autoregressive frame also supplies cumulative `text`. An `error` event terminates the stream.
- Omitting `mode` or specifying `"diffusion"` runs only diffusion. Older clients that omit `timed` receive the original untimed format with one pass per active model per message. The current player always requests timing data for both playback modes.

Pause freezes playback while steps continue to arrive. Stop closes the stream. A pass in progress can finish before the server detects a disconnect. The server omits prompts from application logs and sets `Cache-Control: no-store`. Avoid sensitive inputs. The endpoint is public and allows the cross-origin browser client `https://ericjnielson.github.io`.

## Packaging and limits

The Dockerfile fetches these pinned CPU checkpoints, verifies file sizes and SHA-256 digests, then runs an offline inference check for each model.

| Model | Quantized ONNX files | License |
| --- | ---: | --- |
| [LFM2.5-Encoder-350M-Diffusion](https://huggingface.co/kucukkanat/LFM2.5-Encoder-350M-Diffusion-ONNX/tree/ef1849c795f2187d2c456d0741a3c00e619fd3f1) | 423,745,989 bytes | [LFM Open License](https://huggingface.co/LiquidAI/LFM2.5-Encoder-350M-Diffusion/blob/5bb1c16fd5980ac2b4f7afcde762856aebd8ca0a/LICENSE) |
| [LFM2-700M, 4-bit](https://huggingface.co/onnx-community/LFM2-700M-ONNX/tree/bdfeecd9300145cc1696702b74234d73f683622f) | 559,265,097 bytes | [LFM Open License](https://huggingface.co/onnx-community/LFM2-700M-ONNX/blob/bdfeecd9300145cc1696702b74234d73f683622f/LICENSE) |

The files total about 991 MB including tokenizers and licenses. Keep them outside Git. The image stores them under `/opt/diffusion-model`, outside the web root. Keep the LFM2-700M graph `model_q4.onnx` and its weights `model_q4.onnx_data` together under `lfm2/`. Each instance initializes one cached ONNX Runtime session per requested model on first use. Both run on CPU and stay on the server. Eventlet dispatches passes to native threads. The existing [Cloud Build trigger](DEPLOYMENT.md) deploys pushes to `main`. GitHub Actions remains a manual fallback.

Each generation request permits 4 KiB of JSON, 240 prompt characters, 160 formatted input tokens per model and up to 64 output slots per model. The server checks a shared 90-second budget between passes. Each process allows one active generation and 12 starts per rolling minute. HTTP 429 includes a retry interval. These limits apply per instance. Monitor total Cloud Run resources and billing separately.

## Test and export

From the repository root with Python 3.11+, the project dependencies and Node installed, run the tests without downloading weights.

```sh
python3 -m unittest discover -s tests
node --test tests/*.test.cjs
```

For real inference outside Docker, fetch the assets once and start the portfolio with the same environment variable.

```sh
export DIFFUSION_MODEL_DIR="$(mktemp -d)"
python3 scripts/fetch_diffusion_model.py "$DIFFUSION_MODEL_DIR"
python3 -m scripts.check_diffusion_model
```

Verify one empty warmup POST on page open and one generation POST per submission. Submit both during loading and after **Models ready**. Check both responses, pause, rewind, stop, retry and diffusion-only mode. To replace the recording deliberately, run `python3 scripts/record_diffusion_example.py` and review the updated examples. CPU kernels can change close predictions.

Run `python3 scripts/build_diffusion_lab.py dist/diffusion-lab/index.html` for a single-file export. Opening it directly supports recorded playback. The GitHub Pages export targets the main Cloud Run service. Before publishing it, verify that the main service uses LFM2-700M so the model name, instruction and probability counts match the live responses.
