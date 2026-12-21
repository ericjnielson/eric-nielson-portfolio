"""Install the pinned LFM2.5 diffusion and LFM2 autoregressive checkpoints."""

import argparse
import hashlib
import time
from http.client import HTTPException
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


# Both ONNX conversions retain Liquid AI's LFM Open License v1.0.
HUB = "https://huggingface.co"
UPSTREAM = f"{HUB}/LiquidAI/LFM2.5-Encoder-350M-Diffusion/resolve/5bb1c16fd5980ac2b4f7afcde762856aebd8ca0a"
ONNX = f"{HUB}/kucukkanat/LFM2.5-Encoder-350M-Diffusion-ONNX/resolve/ef1849c795f2187d2c456d0741a3c00e619fd3f1"
LFM2 = f"{HUB}/onnx-community/LFM2-700M-ONNX/resolve/bdfeecd9300145cc1696702b74234d73f683622f"
FILES = {
    "LICENSE": (
        f"{UPSTREAM}/LICENSE",
        10_574, "4d28ca14dedc0b3d0fcc2b3339f0e79931faa33874f3d24f522183a8fc70068c"
    ),
    "tokenizer.json": (
        f"{ONNX}/tokenizer.json",
        4_733_371, "1efc3a6609abf6b63b1f47188d139f3b59973a6a434dffe970a7261a51ed2711"
    ),
    "model_quantized.onnx": (
        f"{ONNX}/onnx/model_quantized.onnx",
        423_745_989, "8199b2c691dcae3394649a606eac3d9dcdf4ec1b21e43df9529024b33490e892"
    ),
    "lfm2/LICENSE": (
        f"{LFM2}/LICENSE",
        10_556, "55a61add48383d18363d9c80355acc747a1b0fb2bdb527964ce0583bb54b689d"
    ),
    "lfm2/tokenizer.json": (
        f"{LFM2}/tokenizer.json",
        3_296_940, "bec04fe03d27dbcb6276b46e7d2325433323a8132a2f0404ea6bbf98250a9211"
    ),
    # The Q4 graph uses the external weight file in this same directory.
    "lfm2/model_q4.onnx": (
        f"{LFM2}/onnx/model_q4.onnx",
        183_625, "496549029747546240c69a5d11221ef3edce8c6d6f41051c42244ba47aedcefb"
    ),
    "lfm2/model_q4.onnx_data": (
        f"{LFM2}/onnx/model_q4.onnx_data",
        559_081_472, "c063f8b36e0aa87cf659cd8c15ac23178fc90a2390f708d556d1d12d59cd2715"
    ),
}


def install(target, url, size, expected):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file() and target.stat().st_size == size:
        with target.open("rb") as existing:
            if hashlib.file_digest(existing, "sha256").hexdigest() == expected:
                print(f"Verified existing {target}")
                return

    for attempt in range(3):
        print(f"Downloading {target} (attempt {attempt + 1})", flush=True)
        output = NamedTemporaryFile(dir=target.parent, delete=False)
        temp = Path(output.name)
        try:
            digest = hashlib.sha256()
            with output, urlopen(url, timeout=60) as source:
                while chunk := source.read(1024 * 1024):
                    if output.tell() + len(chunk) > size:
                        raise ValueError(f"Unexpected size for {target}")
                    digest.update(chunk)
                    output.write(chunk)
            if temp.stat().st_size != size:
                raise OSError(f"Incomplete download for {target}")
            if digest.hexdigest() != expected:
                raise ValueError(f"SHA-256 verification failed for {target}")
            temp.chmod(0o644)
            temp.replace(target)
            print(f"Verified {target}")
            return
        except (OSError, HTTPException):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
        finally:
            temp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory for model files, tokenizers and licenses")
    directory = parser.parse_args().directory
    for name, (url, size, expected) in FILES.items():
        install(directory / name, url, size, expected)
