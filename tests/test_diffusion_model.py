"""Check the sampler and replay using only synthetic logits and the bundled trace."""

import json
import math
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from diffusion_model import BLOCK, MASK, VOCAB, choose, generate, score


class DiffusionModelTest(unittest.TestCase):
    def test_softmax_uses_whole_vocabulary_without_mask_or_alignment(self):
        for shift in (-10000.0, 10000.0):
            z = np.full(65536, shift)
            z[MASK] += 100
            z[VOCAB:] += 200
            z[VOCAB - 1] += 4
            scored = score(z, str)
            expected = 1 + (VOCAB - 2) * math.exp(-4)
            self.assertEqual([t["id"] for t in scored["top"]], [VOCAB - 1, 0, 1, 2, 3])
            self.assertAlmostEqual(scored["sum"], expected)
            self.assertAlmostEqual(scored["top"][0]["p"], 1 / expected)
            self.assertEqual(z[MASK], shift + 100)

    def test_bad_logits_fail(self):
        for z in (np.zeros(5), np.full(VOCAB, np.nan)):
            with self.assertRaises(ValueError):
                score(z, str)

    def test_confidence_prefers_separated_positions_with_stable_ties(self):
        def row(slot, p):
            return {"slot": slot, "top": [{"p": p}]}

        rows = [row(5, .9), row(4, .9), row(2, .6), row(9, .1)]
        self.assertEqual(choose(rows), [rows[1], rows[2]])
        self.assertEqual(choose(rows[:2]), [rows[1], rows[0]])

    @patch("diffusion_model.load_model")
    def test_prompt_is_fixed_and_end_marker_waits_for_all_earlier_positions(self, load):
        tokenizer, session = Mock(), Mock()
        load.return_value = (tokenizer, session)
        prefix = [1, MASK, 11]
        tokenizer.encode.return_value.ids = prefix
        pieces = {40: "Hi", 41: " there", 42: "[/Answer]", 43: "extra"}
        tokenizer.decode.side_effect = lambda ids, **kw: "".join(pieces.get(i, "?") for i in ids)
        seen = []

        def run(outputs, inputs):
            self.assertEqual(outputs, ["logits"])
            ids = inputs["input_ids"][0]
            np.testing.assert_array_equal(ids[:3], prefix)
            self.assertTrue((inputs["attention_mask"] == 1).all())
            seen.append(ids[3:].copy())
            z = np.zeros((1, len(ids), 65536), dtype=np.float32)
            # Commit 0 and 2 first. The marker at 2 must not hide the gap at 1.
            for i, strength in enumerate([19, 16, 20, 14]):
                z[0, 3+i, 40+i] = strength
            return [z]

        session.run.side_effect = run
        ready, first, final = generate("  Hello  ", 32)
        tokenizer.encode.assert_called_once_with("[Question]\nHello\n[/Question]\n\n[Answer]\n")
        self.assertEqual(ready["offset"], 3)
        self.assertTrue((seen[0] == MASK).all())
        self.assertEqual(first["frame"]["accepted"], [2, 0])
        self.assertNotIn("answer", first["frame"])
        np.testing.assert_array_equal(seen[1][:4], [40, MASK, 42, MASK])
        self.assertEqual(final["frame"]["answer"], "Hi there")
        self.assertTrue(final["frame"]["ended"])

    @patch("diffusion_model.load_model")
    def test_oversized_tokenized_prefix_does_no_inference(self, load):
        tokenizer, session = Mock(), Mock()
        load.return_value = (tokenizer, session)
        tokenizer.encode.return_value.ids = [0] * 161
        self.assertEqual(list(generate("hello", 16)), [{"type": "error", "code": "prompt_too_long"}])
        session.run.assert_not_called()

    def test_all_recorded_probabilities_and_choices_match_the_sampler(self):
        path = Path(__file__).resolve().parents[1] / "static/diffusion-example.mjs"
        run = json.loads(path.read_text().split("export default ", 1)[1].strip().removesuffix(";"))
        slots = [None] * run["size"]
        for step, frame in enumerate(run["frames"]):
            block = (step * 2) // BLOCK
            self.assertEqual(frame["block"], block)
            self.assertEqual(
                [r["slot"] for r in frame["rows"]],
                [i for i, t in enumerate(slots) if t is None and i // BLOCK == block],
            )
            for row in frame["rows"]:
                self.assertEqual(len(row["top"]), 5)
                self.assertLessEqual(sum(t["p"] for t in row["top"]), 1 + 1e-12)
                for token in row["top"]:
                    self.assertNotEqual(token["id"], MASK)
                    self.assertLess(token["id"], VOCAB)
                    weight = math.exp(token["z"] - row["top"][0]["z"])
                    self.assertAlmostEqual(token["p"], weight / row["sum"], places=12)
            picks = choose(frame["rows"])
            self.assertEqual(frame["accepted"], [r["slot"] for r in picks])
            for pick in picks:
                slots[pick["slot"]] = pick["top"][0]["token"]
        raw = "".join(s or "" for s in slots)
        self.assertEqual(raw.split("[/Answer]")[0].strip(), run["frames"][-1]["answer"])
