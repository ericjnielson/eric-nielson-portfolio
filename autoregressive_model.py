"""Greedy next-token decoding with the pinned SmolLM2-360M-Instruct graph."""

import os
from functools import lru_cache
from pathlib import Path

import numpy as np

from diffusion_model import score

VOCAB = 49_152
EOS = 2


@lru_cache(maxsize=1)
def load_model():
    import onnxruntime as ort
    from tokenizers import Tokenizer

    root = Path(os.environ.get("DIFFUSION_MODEL_DIR", "/opt/diffusion-model")) / "smollm2"
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    if tokenizer.get_vocab_size() != VOCAB or tokenizer.token_to_id("<|im_end|>") != EOS:
        raise ValueError("Unexpected SmolLM2 tokenizer")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    session = ort.InferenceSession(
        str(root / "model_quantized.onnx"), sess_options=opts,
        providers=["CPUExecutionProvider"],
    )
    return tokenizer, session


def generate(prompt, size):
    """Expose one greedy choice per pass, including the final stop token."""
    tokenizer, session = load_model()
    # Keep the same user instruction on both sides, with SmolLM2's chat delimiters.
    chat = f"<|im_start|>user\n{prompt.strip()}<|im_end|>\n<|im_start|>assistant\n"
    prefix = tokenizer.encode(chat, add_special_tokens=False).ids
    if len(prefix) > 160:
        yield {"type": "error", "code": "prompt_too_long"}
        return
    yield {"type": "ready", "offset": len(prefix)}

    def decode(token_id):
        return tokenizer.decode([token_id], skip_special_tokens=False)

    # Each request starts with zero cached positions. Only the ONNX session
    # and tokenizer are shared across requests.
    cache = {
        node.name: np.empty((1, node.shape[1], 0, node.shape[3]), dtype=np.float32)
        for node in session.get_inputs() if node.name.startswith("past_key_values.")
    }
    outputs = ["logits"] + [name.replace("past_key_values.", "present.") for name in cache]
    answer = []
    ids = np.array([prefix], dtype=np.int64)
    consumed = 0
    for slot in range(size):
        end = consumed + ids.shape[1]
        logits, *present = session.run(outputs, {
            "input_ids": ids,
            "attention_mask": np.ones((1, end), dtype=np.int64),
            "position_ids": np.arange(consumed, end, dtype=np.int64)[None, :],
            **cache,
        })
        cache = dict(zip(cache, present, strict=True))
        consumed = end
        row = {"slot": slot, **score(logits[0, -1], decode, vocab=VOCAB, mask=None)}
        del logits
        chosen = row["top"][0]["id"]
        answer.append(chosen)
        # Byte-level pieces can form one character across multiple passes.
        text = tokenizer.decode(answer, skip_special_tokens=True).strip()
        frame = {"rows": [row], "accepted": [slot], "text": text}
        if chosen == EOS or slot + 1 == size:
            frame.update(answer=text, ended=chosen == EOS)
        yield {"type": "frame", "frame": frame}
        if "answer" in frame:
            return
        ids = np.array([[chosen]], dtype=np.int64)
