import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lyricsgen.align import align  # noqa: E402


def t(i):
    return (float(i), float(i) + 0.5)


class AlignTest(unittest.TestCase):
    def test_exact_match(self):
        jp = ["ngo5", "oi3", "nei5"]
        times, ratio = align(jp, jp, [t(0), t(1), t(2)])
        self.assertEqual(ratio, 1.0)
        self.assertEqual(times, [t(0), t(1), t(2)])

    def test_homophone_with_different_tone_still_matches(self):
        times, ratio = align(["ngo5", "oi3"], ["ngo4", "oi3"], [t(0), t(1)])
        self.assertEqual(ratio, 1.0)

    def test_gap_is_interpolated(self):
        lyric = ["a1", "b1", "c1", "d1", "e1"]
        asr = ["a1", "x1", "e1"]          # b,c,d misrecognised
        times, ratio = align(lyric, asr, [(0.0, 1.0), (1.0, 2.0), (4.0, 5.0)])
        self.assertAlmostEqual(ratio, 2 / 5)
        self.assertEqual(times[0], (0.0, 1.0))
        self.assertEqual(times[4], (4.0, 5.0))
        starts = [s for s, _ in times]
        self.assertEqual(starts, sorted(starts))
        self.assertAlmostEqual(times[1][0], 1.0)
        self.assertAlmostEqual(times[3][1], 4.0)

    def test_unmatched_edges_stay_none(self):
        times, _ = align(["z1", "a1", "b1", "y1"], ["a1", "b1"], [t(0), t(1)])
        self.assertIsNone(times[0])
        self.assertIsNone(times[3])

    def test_unknown_pronunciations_never_match_each_other(self):
        times, ratio = align([None, "a1"], [None, "a1"], [t(0), t(1)])
        self.assertIsNone(times[0])
        self.assertEqual(times[1], t(1))

    def test_repeated_chorus(self):
        verse, chorus = ["v1", "w1"], ["c1", "d1", "e1"]
        lyric = verse + chorus + chorus
        times, ratio = align(lyric, lyric, [t(i) for i in range(len(lyric))])
        self.assertEqual(ratio, 1.0)
        self.assertEqual(times[-1], t(len(lyric) - 1))

    def test_empty(self):
        self.assertEqual(align([], ["a1"], [t(0)]), ([], 0.0))
        self.assertEqual(align(["a1"], [], []), ([None], 0.0))


if __name__ == "__main__":
    unittest.main()
