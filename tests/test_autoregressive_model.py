"""Check LFM2 decoding, cache reuse and probability math without model assets."""

import json
import math
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from autoregressive_model import EOS, VOCAB, generate


class AutoregressiveModelTest(unittest.TestCase):
    def setUp(self):
        self.tokenizer = Mock()
        self.tokenizer.encode.return_value.ids = [90, 91]
        pieces = {100: "Hi", 101: " there", EOS: "<|im_end|>"}

        def decode(ids, skip_special_tokens):
            return "".join(pieces.get(i, "?") for i in ids if i != EOS or not skip_special_tokens)

        self.tokenizer.decode.side_effect = decode
        session = Mock()
        self.keys = ["past_key_values.2.key", "past_key_values.2.value"]
        session.get_inputs.return_value = [
            SimpleNamespace(name="input_ids"),
            SimpleNamespace(name="num_logits_to_keep"),
            SimpleNamespace(name="past_conv.0", shape=["batch", 1536, 3]),
            *(SimpleNamespace(name=k, shape=["batch", 8, "past", 64]) for k in self.keys),
            SimpleNamespace(name="past_conv.3", shape=["batch", 1536, 3]),
        ]
        self.inputs = []
        self.tokens = [100, 101, EOS]
        session.run.side_effect = self.forward
        loader = patch("autoregressive_model.load_model", return_value=(self.tokenizer, session))
        loader.start()
        self.addCleanup(loader.stop)

    def forward(self, outputs, inputs):
        self.assertEqual(outputs, [
            "logits", "present_conv.0", "present.2.key", "present.2.value", "present_conv.3",
        ])
        self.assertEqual(set(inputs), {
            "input_ids", "attention_mask", "num_logits_to_keep", "past_conv.0", "past_conv.3", *self.keys,
        })
        self.assertEqual(inputs["num_logits_to_keep"].shape, ())
        self.assertEqual(inputs["num_logits_to_keep"].dtype, np.int64)
        self.assertEqual(inputs["num_logits_to_keep"], 1)
        self.inputs.append(inputs)
        end = inputs["attention_mask"].shape[1]
        logits = np.full((1, 1, 65_536), 10_000, dtype=np.float32)
        logits[0, -1, 64_400:] += 20  # Padded rows must never win or affect normalization.
        logits[0, -1, self.tokens.pop(0)] += 10
        return [
            logits, inputs["past_conv.0"] + 1,
            np.ones((1, 8, end, 64), np.float32), np.full((1, 8, end, 64), 2, np.float32),
            inputs["past_conv.3"] + 3,
        ]

    def test_only_prompt_then_previous_choice_with_growing_cache(self):
        ready, first, second, final = generate("  Hello  ", 32)
        self.tokenizer.encode.assert_called_once_with(
            "<|im_start|>system\nYou are a helpful assistant. Reply directly in one brief sentence.<|im_end|>\n"
            "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False,
        )
        self.assertEqual(ready, {"type": "ready", "offset": 3})
        frames = [e["frame"] for e in (first, second, final)]
        self.assertEqual([f["accepted"] for f in frames], [[0], [1], [2]])
        self.assertEqual([f["text"] for f in frames], ["Hi", "Hi there", "Hi there"])
        self.assertNotIn("answer", frames[1])
        self.assertEqual(frames[2]["answer"], "Hi there")
        self.assertTrue(frames[2]["ended"])
        self.assertEqual(frames[2]["rows"][0]["top"][0]["token"], "<|im_end|>")

        for index, expected in enumerate(([1, 90, 91], [100], [101])):
            inputs = self.inputs[index]
            np.testing.assert_array_equal(inputs["input_ids"], [expected])
            np.testing.assert_array_equal(inputs["attention_mask"], np.ones((1, 3 + index)))
            start = 0 if not index else 2 + index
            for conv, step in (("past_conv.0", 1), ("past_conv.3", 3)):
                self.assertEqual(inputs[conv].shape, (1, 1536, 3))
                self.assertEqual(inputs[conv].dtype, np.float32)
                self.assertTrue((inputs[conv] == index * step).all())
            for value, key in enumerate(self.keys, 1):
                self.assertEqual(inputs[key].shape, (1, 8, start, 64))
                self.assertEqual(inputs[key].dtype, np.float32)
                self.assertTrue((inputs[key] == value).all())

    def test_probability_uses_all_tokenizer_entries_and_excludes_padded_logits(self):
        self.tokens = [64_399]
        _, event = generate("Hello", 1)
        row, = event["frame"]["rows"]
        self.assertEqual(row["slot"], 0)
        self.assertEqual([t["id"] for t in row["top"]], [64_399, 0, 1, 2, 3])
        expected = 1 + (64_400 - 1) * math.exp(-10)
        self.assertAlmostEqual(row["sum"], expected)
        self.assertAlmostEqual(row["top"][0]["p"], 1 / expected)
        self.assertAlmostEqual(row["top"][3]["p"], math.exp(-10) / expected)

    def test_length_cutoff_and_new_request_with_empty_cache(self):
        _, first, final = generate("Hello", 2)
        self.assertNotIn("answer", first["frame"])
        self.assertFalse(final["frame"]["ended"])
        self.assertEqual(final["frame"]["answer"], "Hi there")
        _, stop = generate("Another question", 16)
        self.assertEqual(stop["frame"]["answer"], "")
        self.assertTrue(stop["frame"]["ended"])
        for key in self.keys:
            self.assertEqual(self.inputs[-1][key].shape[2], 0)
        for key in ("past_conv.0", "past_conv.3"):
            self.assertFalse(self.inputs[-1][key].any())

    def test_prefix_at_limit_includes_bos(self):
        self.tokenizer.encode.return_value.ids = [90] * 159
        ready, _ = generate("hello", 1)
        self.assertEqual(ready, {"type": "ready", "offset": 160})
        self.assertEqual(self.inputs[0]["input_ids"].shape, (1, 160))

    def test_oversized_prefix_returns_error_before_prefill(self):
        self.tokenizer.encode.return_value.ids = [90] * 160
        self.assertEqual(list(generate("hello", 16)), [{"type": "error", "code": "prompt_too_long"}])
        self.assertFalse(self.inputs)


class AutoregressiveReplayTest(unittest.TestCase):
    def test_recording_appends_one_top_choice_per_step(self):
        path = Path(__file__).resolve().parents[1] / "static/diffusion-example.mjs"
        run = json.loads(path.read_text().split("export default ", 1)[1].strip().removesuffix(";"))
        self.assertGreater(run["autoregressiveOffset"], 0)
        frames = run["autoregressive"]
        self.assertTrue(0 < len(frames) <= run["size"])
        output = ""
        for slot, frame in enumerate(frames):
            row, = frame["rows"]
            self.assertEqual(row["slot"], slot)
            self.assertEqual(frame["accepted"], [slot])
            top = row["top"]
            self.assertEqual(len(top), 5)
            self.assertEqual(top, sorted(top, key=lambda t: (-t["z"], t["id"])))
            self.assertLessEqual(sum(t["p"] for t in top), 1 + 1e-12)
            for token in top:
                self.assertTrue(0 <= token["id"] < VOCAB)
                weight = math.exp(token["z"] - top[0]["z"])
                self.assertAlmostEqual(token["p"], weight / row["sum"], places=12)
            ended = top[0]["id"] == EOS
            if not ended:
                output += top[0]["token"]
            self.assertEqual(frame["text"], output.strip())
            self.assertEqual("answer" in frame, ended or slot + 1 == run["size"])
            self.assertEqual("answer" in frame, slot + 1 == len(frames))
        self.assertEqual(frames[-1]["answer"], output.strip())
        self.assertEqual(frames[-1]["ended"], ended)
