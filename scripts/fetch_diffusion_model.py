"""Install the pinned LFM diffusion checkpoint for server-side inference."""

import argparse
import hashlib
import time
from http.client import HTTPException
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


# The ONNX conversion retains Liquid AI's LFM Open License v1.0.
UPSTREAM = "LiquidAI/LFM2.5-Encoder-350M-Diffusion/resolve/5bb1c16fd5980ac2b4f7afcde762856aebd8ca0a"
ONNX = "kucukkanat/LFM2.5-Encoder-350M-Diffusion-ONNX/resolve/ef1849c795f2187d2c456d0741a3c00e619fd3f1"
FILES = {
    f"{UPSTREAM}/LICENSE": (
        10_574, "4d28ca14dedc0b3d0fcc2b3339f0e79931faa33874f3d24f522183a8fc70068c"
    ),
    f"{ONNX}/tokenizer.json": (
        4_733_371, "1efc3a6609abf6b63b1f47188d139f3b59973a6a434dffe970a7261a51ed2711"
    ),
    f"{ONNX}/onnx/model_quantized.onnx": (
        423_745_989, "8199b2c691dcae3394649a606eac3d9dcdf4ec1b21e43df9529024b33490e892"
    ),
}


def install(directory, name, size, expected):
    target = directory / Path(name).name
    if target.is_file() and target.stat().st_size == size:
        with target.open("rb") as existing:
            if hashlib.file_digest(existing, "sha256").hexdigest() == expected:
                print(f"Verified existing {target.name}")
                return

    url = f"https://huggingface.co/{name}"
    for attempt in range(3):
        print(f"Downloading {target.name} (attempt {attempt + 1})", flush=True)
        output = NamedTemporaryFile(dir=directory, delete=False)
        temp = Path(output.name)
        try:
            digest = hashlib.sha256()
            with output, urlopen(url, timeout=60) as source:
                while chunk := source.read(1024 * 1024):
                    if output.tell() + len(chunk) > size:
                        raise ValueError(f"Unexpected size for {name}")
                    digest.update(chunk)
                    output.write(chunk)
            if temp.stat().st_size != size:
                raise OSError(f"Incomplete download for {name}")
            if digest.hexdigest() != expected:
                raise ValueError(f"SHA-256 verification failed for {name}")
            temp.chmod(0o644)
            temp.replace(target)
            print(f"Verified {target.name}")
            return
        except (OSError, HTTPException):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
        finally:
            temp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory for the model, tokenizer and license")
    directory = parser.parse_args().directory
    directory.mkdir(parents=True, exist_ok=True)
    for name, (size, expected) in FILES.items():
        install(directory, name, size, expected)
