import importlib.util
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lyricsgen.constrained import allowed_at, single_char_token_ids, stop_token_ids  # noqa: E402

VOCAB = ["我", "唱得", "\n", "a", "愛", "<|endoftext|>", "�", "，", "歌", " 你"]


class FakeTok:
    eos_token_id = 5

    def __len__(self):
        return len(VOCAB)

    def decode(self, ids, skip_special_tokens=False):
        return "".join(VOCAB[i] for i in ids)

    def encode(self, text, add_special_tokens=False):
        return [VOCAB.index(text)]


class ConstrainedTest(unittest.TestCase):
    def test_single_char_tokens(self):
        # only tokens that are exactly one Chinese character: not words, punctuation,
        # partial bytes, spaces or special tokens
        self.assertEqual(single_char_token_ids(FakeTok()), [0, 4, 8])

    def test_stop_tokens(self):
        self.assertEqual(stop_token_ids(FakeTok()), [2, 5])

    def test_allowed_per_step(self):
        chars, stops = [0, 4, 8], [2, 5]
        self.assertEqual([allowed_at(s, 3, chars, stops) for s in range(4)],
                         [chars, chars, chars, stops])


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"),
                     "torch/transformers not installed")
class ProcessorTest(unittest.TestCase):
    def test_masks_scores(self):
        import torch
        from lyricsgen.constrained import make_processor

        proc = make_processor(prompt_len=4, n_notes=2, char_ids=[0, 4, 8], stop_ids=[2, 5])
        scores = torch.zeros(1, 12)                      # model vocab may be larger than the tokenizer's
        for step, allowed in [(0, {0, 4, 8}), (1, {0, 4, 8}), (2, {2, 5})]:
            ids = torch.zeros(1, 4 + step, dtype=torch.long)
            out = proc(ids, scores.clone())
            self.assertEqual({i for i in range(12) if out[0, i] > -float("inf")}, allowed)


if __name__ == "__main__":
    unittest.main()
