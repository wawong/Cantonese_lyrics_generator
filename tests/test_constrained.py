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



class SteeringTest(unittest.TestCase):
    def test_steer_delta(self):
        from lyricsgen.constrained import FOLLOW, OPPOSE, UNKNOWN, steer_delta

        self.assertEqual(steer_delta(2, 4, +1), FOLLOW)      # melody up, tone up
        self.assertEqual(steer_delta(2, 0, +1), -OPPOSE)     # melody up, tone down
        self.assertEqual(steer_delta(2, 2, +1), 0.0)         # oblique
        self.assertEqual(steer_delta(3, 3, 0), FOLLOW)       # level and level
        self.assertEqual(steer_delta(3, 4, 0), 0.0)          # oblique
        self.assertEqual(steer_delta(None, 4, +1), 0.0)      # first note
        self.assertEqual(steer_delta(2, 4, None), 0.0)       # after a rest
        self.assertEqual(steer_delta(2, None, +1), -UNKNOWN)
        self.assertEqual(steer_delta(2, 0, +1, weight=0.5), -OPPOSE * 0.5)

    def test_melody_signs(self):
        from lyricsgen.constrained import melody_signs

        midis = [60.0, 62.0, 62.3, None, 58.0, 55.0]
        starts = [0.0, 0.3, 0.6, 0.9, 1.2, 1.8]
        ends = [0.3, 0.6, 0.9, 1.2, 1.5, 2.1]               # rest before the last note
        self.assertEqual(melody_signs(midis), [None, 1, 0, None, None, -1])
        self.assertEqual(melody_signs(midis, starts, ends), [None, 1, 0, None, None, None])


@unittest.skipUnless(importlib.util.find_spec("pycantonese"), "pycantonese not installed")
class ToneLookupTest(unittest.TestCase):
    def test_token_tone_classes(self):
        from lyricsgen.constrained import token_tone_classes

        # 我 ngo5 -> 2, 愛 oi3 -> 3, 歌 go1 -> 4
        self.assertEqual(token_tone_classes(FakeTok(), [0, 4, 8]), {0: 2, 4: 3, 8: 4})


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"),
                     "torch/transformers not installed")
class SteeredProcessorTest(unittest.TestCase):
    def test_penalises_opposing_tone(self):
        import torch
        from lyricsgen.constrained import FOLLOW, OPPOSE, make_processor

        classes = {0: 2, 4: 3, 8: 4}
        proc = make_processor(prompt_len=2, n_notes=3, char_ids=[0, 4, 8], stop_ids=[2, 5],
                              classes=classes, msigns=[None, -1, +1])
        ids = torch.tensor([[7, 7, 4]])                  # previous character: 愛 (level 3)
        out = proc(ids, torch.zeros(1, 10))              # step 1: melody goes down
        self.assertAlmostEqual(out[0, 0].item(), FOLLOW)      # 我 (2): down, with the melody
        self.assertAlmostEqual(out[0, 4].item(), 0.0)         # 愛 (3): level, oblique
        self.assertAlmostEqual(out[0, 8].item(), -OPPOSE)     # 歌 (4): up, against
        self.assertEqual(out[0, 3].item(), -float("inf"))     # not a single character


if __name__ == "__main__":
    unittest.main()
