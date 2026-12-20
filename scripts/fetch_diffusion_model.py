"""Install the pinned LFM diffusion and SmolLM2 autoregressive checkpoints."""

import argparse
import hashlib
import time
from http.client import HTTPException
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


# The ONNX conversion retains Liquid AI's LFM Open License v1.0.
HUB = "https://huggingface.co"
UPSTREAM = f"{HUB}/LiquidAI/LFM2.5-Encoder-350M-Diffusion/resolve/5bb1c16fd5980ac2b4f7afcde762856aebd8ca0a"
ONNX = f"{HUB}/kucukkanat/LFM2.5-Encoder-350M-Diffusion-ONNX/resolve/ef1849c795f2187d2c456d0741a3c00e619fd3f1"
SMOLLM2 = f"{HUB}/HuggingFaceTB/SmolLM2-360M-Instruct/resolve/a10cc1512eabd3dde888204e902eca88bddb4951"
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
    # The SmolLM2 repository declares Apache 2.0 in its model card.
    "smollm2/LICENSE": (
        "https://www.apache.org/licenses/LICENSE-2.0.txt",
        11_358, "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"
    ),
    "smollm2/tokenizer.json": (
        f"{SMOLLM2}/tokenizer.json",
        2_104_556, "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"
    ),
    "smollm2/model_quantized.onnx": (
        f"{SMOLLM2}/onnx/model_quantized.onnx",
        364_564_671, "57987a3a24dc34ad2cb5e7e566840ccaece095e35a24ae4fc5b3086c7ddd6918"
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
