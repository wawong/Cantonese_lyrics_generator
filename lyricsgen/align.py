"""Match the known lyrics to timestamped speech-recognition output.

The matching is done on toneless Jyutping, so homophone and script errors
(e.g. 佢/渠, simplified/traditional) don't break it. Characters
between two matched anchors get evenly spaced times. Characters before the
first or after the last anchor are left without timing.

Uses only the standard library so it can be unit-tested anywhere.
"""
from difflib import SequenceMatcher


def _key(jp, idx, side):
    # Unknown pronunciations get unique placeholders so they never match.
    return jp[:-1] if jp else f"?{side}{idx}"


def align(lyric_jp, asr_jp, asr_times):
    """Return (times, match_ratio).

    lyric_jp:  Jyutping (or None) for each lyric character.
    asr_jp:    Jyutping (or None) for each recognised character.
    asr_times: (start, end) seconds for each recognised character.
    times:     (start, end) or None for each lyric character.
    """
    n = len(lyric_jp)
    times = [None] * n
    if n == 0 or not asr_jp:
        return times, 0.0

    a = [_key(j, i, "L") for i, j in enumerate(lyric_jp)]
    b = [_key(j, i, "A") for i, j in enumerate(asr_jp)]
    for blk in SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks():
        for k in range(blk.size):
            times[blk.a + k] = asr_times[blk.b + k]

    # Drop anchors that would make time go backwards.
    last = -1.0
    for i, t in enumerate(times):
        if t is None:
            continue
        if t[0] < last:
            times[i] = None
        else:
            last = t[0]

    anchors = [i for i, t in enumerate(times) if t is not None]
    ratio = len(anchors) / n

    # Spread unmatched characters evenly across the gap between two anchors.
    for left, right in zip(anchors, anchors[1:]):
        gap = right - left - 1
        if gap == 0:
            continue
        t0, t1 = times[left][1], times[right][0]
        if t1 <= t0:
            t0, t1 = times[left][0], times[right][0]
        step = (t1 - t0) / gap if t1 > t0 else 0.0
        for k in range(1, gap + 1):
            s = t0 + step * (k - 1) if t1 > t0 else t0
            times[left + k] = (s, s + step)
    return times, ratio
