"""Exercise the packaged CPU model without contacting an inference provider."""

from diffusion_model import generate


def check():
    events = generate("Name a planet.", 16)
    if next(events)["type"] != "ready":
        raise RuntimeError("Could not start diffusion")
    steps = 0
    for event in events:
        frame = event["frame"]
        if len(frame["accepted"]) != 2 or len(frame["rows"]) != 16 - 2 * steps:
            raise RuntimeError("Invalid denoising frame")
        steps += 1
        if "answer" in frame:
            print(f"Diffusion CPU smoke test passed in {steps} steps")
            return
    raise RuntimeError("No terminal diffusion frame")


if __name__ == "__main__":
    check()
