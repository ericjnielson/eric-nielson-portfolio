"""Greedy next-token decoding with the pinned 4-bit LFM2-700M graph."""

import os
from functools import lru_cache
from pathlib import Path

import numpy as np

from diffusion_model import score

# Only the first 64,400 output rows have corresponding tokenizer entries.
VOCAB = 64_400
BOS = 1
EOS = 7
SYSTEM = "You are a helpful assistant. Reply directly in one brief sentence."


@lru_cache(maxsize=1)
def load_model():
    import onnxruntime as ort
    from tokenizers import Tokenizer

    root = Path(os.environ.get("DIFFUSION_MODEL_DIR", "/opt/diffusion-model")) / "lfm2"
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    if (tokenizer.get_vocab_size() != VOCAB or tokenizer.token_to_id("<|startoftext|>") != BOS
            or tokenizer.token_to_id("<|im_start|>") != 6 or tokenizer.token_to_id("<|im_end|>") != EOS):
        raise ValueError("Unexpected LFM2-700M tokenizer")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
    session = ort.InferenceSession(
        str(root / "model_q4.onnx"), sess_options=opts,
        providers=["CPUExecutionProvider"],
    )
    return tokenizer, session


def generate(prompt, size):
    """Expose one greedy choice per pass, including the final stop token."""
    tokenizer, session = load_model()
    # Follow the LFM2 chat template. Count the system instruction, delimiters
    # and beginning-of-text token in the context displayed by the lab.
    chat = (f"<|im_start|>system\n{SYSTEM}<|im_end|>\n"
            f"<|im_start|>user\n{prompt.strip()}<|im_end|>\n"
            "<|im_start|>assistant\n")
    prefix = [BOS] + tokenizer.encode(chat, add_special_tokens=False).ids
    if len(prefix) > 160:
        yield {"type": "error", "code": "prompt_too_long"}
        return
    yield {"type": "ready", "offset": len(prefix)}

    def decode(token_id):
        return tokenizer.decode([token_id], skip_special_tokens=False)

    # LFM2 interleaves fixed-width convolution history with growing attention
    # caches. Both belong to this request, even on a preloaded session.
    cache = {}
    outputs = ["logits"]
    for node in session.get_inputs():
        if node.name.startswith("past_conv."):
            cache[node.name] = np.zeros((1, *node.shape[1:]), dtype=np.float32)
            outputs.append(node.name.replace("past_conv.", "present_conv."))
        elif node.name.startswith("past_key_values."):
            cache[node.name] = np.empty((1, node.shape[1], 0, node.shape[3]), dtype=np.float32)
            outputs.append(node.name.replace("past_key_values.", "present."))
    answer = []
    ids = np.array([prefix], dtype=np.int64)
    consumed = 0
    for slot in range(size):
        end = consumed + ids.shape[1]
        logits, *present = session.run(outputs, {
            "input_ids": ids,
            "attention_mask": np.ones((1, end), dtype=np.int64),
            "num_logits_to_keep": np.array(1, dtype=np.int64),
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
