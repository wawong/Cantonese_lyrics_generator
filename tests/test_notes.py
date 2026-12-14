import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    import numpy as np
except ImportError:  # pragma: no cover
    raise unittest.SkipTest("numpy not installed")

from lyricsgen import notes as N  # noqa: E402
from lyricsgen.dataset import make_prompt, rests_of  # noqa: E402
from lyricsgen.metrics import agreement, non_opposing, tone_pairs  # noqa: E402


def track(spec, vibrato=0.3, seed=0):
    """spec: list of (seconds, midi or None) -> 10 ms frames with vibrato and noise."""
    rng = np.random.default_rng(seed)
    out = []
    for dur, m in spec:
        n = int(round(dur * N.FPS))
        if m is None:
            out += [np.nan] * n
        else:
            t = np.arange(n) / N.FPS
            out += list(m + vibrato * np.sin(2 * np.pi * 5.5 * t) + rng.normal(0, 0.05, n))
    return np.array(out, dtype=np.float32)


class SegmentTest(unittest.TestCase):
    def test_steps_and_rests(self):
        f = track([(0.3, 60), (0.3, 62), (0.2, None), (0.4, 64), (0.25, 60)])
        notes = N.segment_notes(f)
        self.assertEqual([round(p) for _, _, p in notes], [60, 62, 64, 60])
        self.assertAlmostEqual(notes[2][0], 0.8, delta=0.03)      # starts after the rest

    def test_vibrato_does_not_split(self):
        notes = N.segment_notes(track([(1.0, 65)], vibrato=0.5))
        self.assertEqual(len(notes), 1)

    def test_single_frame_dropout_bridged(self):
        f = track([(0.4, 60)])
        f[20] = np.nan
        self.assertEqual(len(N.segment_notes(f)), 1)

    def test_short_glide_merged(self):
        notes = N.segment_notes(track([(0.3, 60), (0.03, 61), (0.3, 62)]))
        self.assertEqual(len(notes), 2)


class SnapTest(unittest.TestCase):
    def test_fixes_shifted_whisper_times(self):
        # 4 notes; Whisper's times are shifted ~0.12 s late and evenly spread
        f = track([(0.3, 60), (0.3, 62), (0.15, None), (0.3, 64), (0.3, 59)])
        whisper = [(0.12, 0.42), (0.42, 0.72), (0.72, 1.02), (1.02, 1.32)]
        out, _ = N.snap_to_notes(whisper, f)
        self.assertEqual([round(m) for _, _, m in out], [60, 62, 64, 59])
        self.assertAlmostEqual(out[2][0], 0.75, delta=0.03)

    def test_melisma_takes_first_note(self):
        f = track([(0.3, 60), (0.25, 62), (0.25, 64), (0.3, 57)])
        out, _ = N.snap_to_notes([(0.0, 0.3), (0.3, 0.8), (0.8, 1.1)], f)
        self.assertEqual([round(m) for _, _, m in out], [60, 62, 57])
        self.assertAlmostEqual(out[1][1], 0.8, delta=0.03)        # held through both notes

    def test_repeated_pitch_shared(self):
        f = track([(0.8, 60)])                                    # two syllables, no gap
        out, _ = N.snap_to_notes([(0.0, 0.4), (0.4, 0.8)], f)
        self.assertTrue(all(o and round(o[2]) == 60 for o in out))
        self.assertLess(out[0][1], out[1][1])

    def test_unknown_times_and_empty(self):
        f = track([(0.3, 60), (0.3, 62), (0.3, 64)])
        out, _ = N.snap_to_notes([(0.0, 0.3), None, (0.6, 0.9)], f)
        self.assertEqual([round(m) for _, _, m in out], [60, 62, 64])
        self.assertEqual(N.snap_to_notes([], f)[0], [])
        self.assertEqual(N.snap_to_notes([None, None], f)[0], [None, None])


class RestTest(unittest.TestCase):
    def test_metrics_skip_rests(self):
        midis, cls = [60, 62, 58], [2, 3, 4]          # 2nd step opposes (melody down, tone up)
        self.assertEqual(non_opposing(tone_pairs(midis, cls)), 0.5)
        starts, ends = [0.0, 0.3, 0.9], [0.3, 0.6, 1.2]  # rest before the 3rd note
        ps = tone_pairs(midis, cls, starts, ends)
        self.assertEqual(len(ps), 1)
        self.assertEqual(non_opposing(ps), 1.0)

    def test_oblique_is_not_opposing(self):
        ps = [(2.0, 0), (0.0, 1), (3.0, 1), (-3.0, 1)]   # oblique, oblique, parallel, opposing
        self.assertEqual(non_opposing(ps), 0.75)
        self.assertEqual(agreement(ps), 0.25)

    def test_prompt_marks_rests(self):
        rests = rests_of([0.0, 0.3, 0.9], [0.3, 0.6, 1.2])
        self.assertEqual(rests, [False, False, True])
        p = make_prompt("上一句", [60.0, 62.0, 58.0], [0.3, 0.3, 0.3], rests)
        self.assertIn("音高：2 4 | 0", p)
        self.assertIn("走向：· +2 | -4", p)
        self.assertIn("時值：中 中 | 中", p)


if __name__ == "__main__":
    unittest.main()
