"""Exercise both packaged CPU models offline before deploying a revision."""

from autoregressive_model import generate as autoregressive
from diffusion_model import generate as diffusion


def check():
    for name, generate, count in (("diffusion", diffusion, 2), ("autoregressive", autoregressive, 1)):
        events = generate("Name a planet.", 16)
        if next(events)["type"] != "ready":
            raise RuntimeError(f"Could not start {name}")
        for index, event in enumerate(events):
            frame = event["frame"]
            expected = 16 - 2 * index if count == 2 else 1
            if len(frame["accepted"]) != count or len(frame["rows"]) != expected:
                raise RuntimeError(f"Invalid {name} frame")
            if "answer" in frame:
                print(f"{name} CPU smoke test passed in {index + 1} steps")
                break
        else:
            raise RuntimeError(f"No terminal {name} frame")


if __name__ == "__main__":
    check()
