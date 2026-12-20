# Diffusion Lab

[Diffusion Lab](../templates/diffusion_lab.html) is an interactive image diffusion experiment at `/diffusion-lab`. It rasterizes the visitor’s text into pixels. The browser handles the noise, plots, calculations and model fitting locally.

## Try it

1. Type a short phrase. Press **Play** or move the slider to add noise.
2. Choose step 500. Both weights equal about 0.707. Use **Pixel inspector** to compare a letter with the background. You can select a pixel by tapping the image or using the arrow keys while the image has focus.
3. Choose step 1,000. Change the word, then return to step 1,000. The two images match because the signal weight is zero. **New noise** changes the random field.
4. Select **Train and test** to compare a zero-noise guess with a linear predictor. Expand **See the learned equation** for the fitted coefficients.

## Run locally

A minimal Flask environment can serve the lab through `main.py` without initializing other models or using API keys. From the repository root, run these commands using Python 3.11 or 3.12.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install flask flask-cors python-dotenv
.venv/bin/python -m flask --app main:app run --port 5193
```

Open [the lab on localhost](http://127.0.0.1:5193/diffusion-lab). The full portfolio also registers this route in `app.py`.

## How the image changes

The [forward diffusion equation from Ho et al.](https://arxiv.org/pdf/2006.11239#page=2) gives the noisy image at a chosen step directly.

$$
x_t = \sqrt{\bar{\alpha}_t} x_0 + \sqrt{1-\bar{\alpha}_t} \epsilon
$$

Letter interiors have a clean value of +1. The background is −1. Each pixel gets a seeded standard normal draw. The lab uses a simplified version of the [cosine schedule in Nichol and Dhariwal](https://proceedings.mlr.press/v139/nichol21a/nichol21a.pdf#page=4) with exact endpoints.

$$
\bar{\alpha}_t = \cos^2\left(\frac{\pi t}{2000}\right)
$$

| Step | Signal weight | Noise weight | Output for a +1 pixel with noise −0.4 |
| ---: | ---: | ---: | ---: |
| 0 | 1.000 | 0.000 | 1.000 |
| 500 | 0.707 | 0.707 | 0.424 |
| 1,000 | 0.000 | 1.000 | −0.400 |

A single noise draw per pixel makes the slider repeatable. Each frame has the desired distribution at that step. A Markov forward chain would draw fresh noise for each transition. Scrubbing backward recomputes earlier frames from the original image. Color clipping affects only the display.

## What the model learns

At step 650, a two-feature least-squares model learns to predict the added noise on an image of **LIGHT**. Each prediction uses the noisy pixel and the mean of its neighbors in a 7 × 7 window, excluding the center. Testing uses the visitor’s text and a separate noise field. The score compares predicted noise to the known noise using mean squared error.

The model subtracts the weighted prediction from the noisy image and divides by the signal weight. This illustrates one denoising estimate. A generative diffusion system would learn across many images and timesteps and run a reverse sampling procedure.

## Tests

Run `node --test tests/diffusion-*.test.mjs` with Node 20 or newer. The tests cover the schedule, noise statistics, repeatability, unclipped arithmetic, local features and performance on a separate test image. They require no npm packages.
