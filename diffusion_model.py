"""Greedy masked diffusion with the pinned LFM2.5 instruction model."""

import os
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

MASK = 16
VOCAB = 64_402
BLOCK = 16
PER_PASS = 2
END_MARKER = re.compile(r"\[/Answer\]|\[Question\]|\[SYS\]|<\|im_end\|>")


@lru_cache(maxsize=1)
def load_model():
    # The route admits one run at a time. Other portfolio routes never initialize ORT.
    import onnxruntime as ort
    from tokenizers import Tokenizer

    directory = Path(os.environ.get("DIFFUSION_MODEL_DIR", "/opt/diffusion-model"))
    tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
    if tokenizer.get_vocab_size() != VOCAB or tokenizer.token_to_id("<|mask|>") != MASK:
        raise ValueError("Unexpected diffusion tokenizer")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    session = ort.InferenceSession(
        str(directory / "model_quantized.onnx"), sess_options=opts,
        providers=["CPUExecutionProvider"],
    )
    return tokenizer, session


def score(logits, decode, *, vocab=VOCAB, mask=MASK):
    """Keep five candidates but normalize against every allowed token."""
    if len(logits) < vocab:
        raise ValueError("Incomplete logit row")
    z = logits[:vocab].astype(np.float64)
    if mask is not None:
        z[mask] = -np.inf
    # Resolve ties in token-id order, including at the top-five cutoff.
    cutoff = np.partition(z, -5)[-5]
    ids = np.flatnonzero(z >= cutoff)
    ids = ids[np.argsort(-z[ids], kind="stable")[:5]]
    weights = np.exp(z - z.max())
    total = float(weights.sum())
    if not np.isfinite(total):
        raise ValueError("Invalid model score")
    return {
        "sum": total,
        "top": [
            {"id": int(i), "token": decode(int(i)), "z": float(z[i]), "p": float(weights[i] / total)}
            for i in ids
        ],
    }


def choose(rows):
    ranked = sorted(rows, key=lambda r: (-r["top"][0]["p"], r["slot"]))
    first = ranked[0]
    second = next((r for r in ranked if abs(r["slot"] - first["slot"]) > 1), ranked[1])
    return [first, second]


def generate(prompt, size):
    """Yield one ready message and one inspectable frame per forward pass."""
    tokenizer, session = load_model()
    prefix = tokenizer.encode(f"[Question]\n{prompt.strip()}\n[/Question]\n\n[Answer]\n").ids
    offset = len(prefix)
    # Bound CPU and peak logits memory even for input that expands into byte tokens.
    if offset > 160:
        yield {"type": "error", "code": "prompt_too_long"}
        return
    ids = np.full((1, offset + size), MASK, dtype=np.int64)
    ids[0, :offset] = prefix
    answer = ids[0, offset:]
    inputs = {"input_ids": ids, "attention_mask": np.ones_like(ids)}
    yield {"type": "ready", "offset": offset}

    @lru_cache(maxsize=512)
    def decode(token_id):
        return tokenizer.decode([token_id], skip_special_tokens=False)

    for step in range(0, size, PER_PASS):
        block = step // BLOCK
        end = (block + 1) * BLOCK
        logits = session.run(["logits"], inputs)[0][0]
        rows = [
            {"slot": i, **score(logits[offset + i], decode)}
            for i in range(end - BLOCK, end) if answer[i] == MASK
        ]
        del logits
        picks = choose(rows)
        for row in picks:
            answer[row["slot"]] = row["top"][0]["id"]
        frame = {"block": block, "rows": rows, "accepted": [r["slot"] for r in picks]}
        # Only stop on a contiguous decoded prefix. A gap before a predicted
        # closing marker still needs to be filled, even if the marker is confident.
        open_slots = np.flatnonzero(answer == MASK)
        prefix_end = int(open_slots[0]) if open_slots.size else size
        raw = tokenizer.decode(answer[:prefix_end].tolist(), skip_special_tokens=False)
        match = END_MARKER.search(raw)
        if match or prefix_end == size:
            text = raw[:match.start()] if match else raw
            frame["answer"] = text.replace("<|pad|>", "").strip()
            frame["ended"] = bool(open_slots.size)
        yield {"type": "frame", "frame": frame}
        if "answer" in frame:
            return
