"""Does a lyric's tone contour (0243) follow the melody? Standard library only."""
import math

SAME = 0.75  # notes within this many semitones count as the same pitch


def _sign(x, eps=0.0):
    return 0 if abs(x) <= eps else (1 if x > 0 else -1)


def _ok(v):
    return v is not None and not (isinstance(v, float) and math.isnan(v))


def tone_pairs(midis, classes):
    """(pitch step, 0243 step) for each neighbouring pair where both are known."""
    out = []
    for i in range(1, min(len(midis), len(classes))):
        if all(_ok(v) for v in (midis[i - 1], midis[i], classes[i - 1], classes[i])):
            out.append((midis[i] - midis[i - 1], classes[i] - classes[i - 1]))
    return out


def agreement(pairs):
    """Fraction of pairs whose melody direction (up/down/same) matches the tone direction."""
    pairs = list(pairs)
    if not pairs:
        return None
    return sum(_sign(dm, SAME) == _sign(dc) for dm, dc in pairs) / len(pairs)
