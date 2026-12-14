"""Does a lyric's tone contour (0243) follow the melody? Standard library only.

Two scores over neighbouring notes:
  non_opposing  share of pairs where melody and tone do NOT move in opposite
                directions. Level-vs-moving (oblique) is fine. This is the
                standard measure and what lyricists actually follow.
  agreement     stricter: melody and tone move the same way (up/down/level).
Pairs across a rest (a gap of REST seconds or more) are skipped: the rule
applies within a musical phrase, not across a breath.
"""
import math

SAME = 0.75   # notes within this many semitones count as the same pitch
REST = 0.15   # seconds of silence that separate two musical phrases


def _sign(x, eps=0.0):
    return 0 if abs(x) <= eps else (1 if x > 0 else -1)


def _ok(v):
    return v is not None and not (isinstance(v, float) and math.isnan(v))


def tone_pairs(midis, classes, starts=None, ends=None, rest=REST):
    """(pitch step, 0243 step) for each neighbouring pair where both are known.

    With starts/ends (seconds), pairs separated by a rest are left out.
    """
    out = []
    for i in range(1, min(len(midis), len(classes))):
        if not all(_ok(v) for v in (midis[i - 1], midis[i], classes[i - 1], classes[i])):
            continue
        if starts is not None and ends is not None and _ok(starts[i]) and _ok(ends[i - 1]) \
                and starts[i] - ends[i - 1] >= rest:
            continue
        out.append((midis[i] - midis[i - 1], classes[i] - classes[i - 1]))
    return out


def agreement(pairs):
    """Fraction of pairs whose melody direction (up/down/same) matches the tone direction."""
    pairs = list(pairs)
    if not pairs:
        return None
    return sum(_sign(dm, SAME) == _sign(dc) for dm, dc in pairs) / len(pairs)


def non_opposing(pairs):
    """Fraction of pairs where melody and tone don't move in opposite directions."""
    pairs = list(pairs)
    if not pairs:
        return None
    return sum(_sign(dm, SAME) * _sign(dc) != -1 for dm, dc in pairs) / len(pairs)
