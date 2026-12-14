"""Note segmentation and snapping characters onto sung notes (numpy only).

Whisper's timestamps for Chinese are rough (often off by a syllable), so a
character can get the pitch of the neighbouring note. Here we:

1. segment the pitch track (MIDI per 10 ms frame, NaN = unvoiced) into notes,
   splitting at unvoiced gaps and at pitch changes that are held longer
   than vibrato;
2. align the song's characters to those notes with one monotonic dynamic
   program over the whole song. A character takes one or more consecutive
   notes (a melisma), several characters can share one long note (repeated
   pitches without a gap), and stray notes (breaths, backing vocals) can be
   skipped. Each choice costs its distance from Whisper's timing.

A character's pitch is the median of the first note it is sung on; in a
melisma, the onset note is what the word's tone has to fit.
"""
import math

import numpy as np

SR = 16000
HOP = 160                 # 10 ms frames
FPS = SR / HOP

MIN_NOTE = 5              # frames (50 ms): shorter pieces are glides, merged away
SPLIT_SEMITONES = 0.8     # a held change this big starts a new note (vibrato is ~±0.5)
SPLIT_HOLD = 4            # frames the new pitch must hold
REF_WINDOW = 30           # frames (300 ms) the current note's pitch is measured over
GAP = 2                   # frames of silence that always end a note


def note_of(midi_frames, start, end, min_voiced=0.3):
    """Median MIDI pitch over [start, end] seconds, or None if mostly unvoiced."""
    a = int(start * FPS)
    b = max(a + 1, int(end * FPS))
    seg = midi_frames[a:b]
    if seg.size == 0:
        return None
    voiced = seg[~np.isnan(seg)]
    if voiced.size < min_voiced * seg.size:
        return None
    return round(float(np.median(voiced)), 2)


def _median_smooth(x, k=5):
    out = x.copy()
    h = k // 2
    for i in range(len(x)):
        w = x[max(0, i - h):i + h + 1]
        w = w[~np.isnan(w)]
        if w.size and not np.isnan(x[i]):
            out[i] = np.median(w)
    return out


def segment_notes(midi_frames):
    """-> list of (start_s, end_s, midi) notes, in time order."""
    f = np.asarray(midi_frames, dtype=np.float64)
    n = len(f)
    voiced = ~np.isnan(f)
    notes, i = [], 0
    while i < n:
        if not voiced[i]:
            i += 1
            continue
        # a voiced run; dropouts shorter than GAP frames are bridged
        j = i
        while j < n and (voiced[j] or (j + GAP - 1 < n and voiced[j:j + GAP].any()
                                       and voiced[min(n - 1, j + GAP - 1)])):
            j += 1
        while j > i and not voiced[j - 1]:
            j -= 1
        run = f[i:j].copy()
        nan = np.isnan(run)
        if nan.any():                      # fill bridged dropouts from neighbours
            idx = np.arange(len(run))
            run[nan] = np.interp(idx[nan], idx[~nan], run[~nan])
        run = _median_smooth(run)
        # split the voiced run at held pitch changes
        start, k = 0, 1
        while k < len(run):
            ref = np.median(run[max(start, k - REF_WINDOW):k])  # > 1 vibrato cycle
            ahead = run[k:k + SPLIT_HOLD]
            if (len(ahead) == SPLIT_HOLD and np.all(np.abs(ahead - ref) > SPLIT_SEMITONES)
                    and np.all(np.sign(ahead - ref) == np.sign(ahead[0] - ref))):
                notes.append([i + start, i + k])
                start = k
            k += 1
        notes.append([i + start, j])
        i = j

    # merge glides (too-short pieces) into the closer-pitched neighbour
    def pitch(a, b):
        return float(np.median(f[a:b][~np.isnan(f[a:b])]))

    changed = True
    while changed and len(notes) > 1:
        changed = False
        for idx, (a, b) in enumerate(notes):
            if b - a >= MIN_NOTE:
                continue
            p = pitch(a, b)
            cands = []
            if idx > 0 and notes[idx - 1][1] == a:
                cands.append((abs(pitch(*notes[idx - 1]) - p), idx - 1))
            if idx + 1 < len(notes) and notes[idx + 1][0] == b:
                cands.append((abs(pitch(*notes[idx + 1]) - p), idx + 1))
            if cands:
                _, nb = min(cands)
                lo, hi = sorted((idx, nb))
                notes[lo] = [notes[lo][0], notes[hi][1]]
                del notes[hi]
            else:
                del notes[idx]          # an isolated blip
            changed = True
            break
    return [(a / FPS, b / FPS, round(pitch(a, b), 2)) for a, b in notes]


# --- alignment ---------------------------------------------------------------
SIGMA = 0.25          # seconds: how far we trust Whisper's timing
MAX_TIME_COST = 6.0
SKIP_NOTE = 1.2       # cost of leaving a note unsung (breath, backing vocal, noise)
NO_NOTE = 4.0         # cost of a character with no note at all
MELISMA = 0.6         # extra cost per additional note held by one character
SHARE = 0.8           # extra cost per additional character on one note
MAX_MELISMA, MAX_SHARE = 4, 3
WINDOW = 1.5          # seconds: only consider notes this close to a character's timing


def _time_cost(center, t):
    if t is None:
        return 0.0
    return min(MAX_TIME_COST, ((center - t) / SIGMA) ** 2 / 2)


def snap_to_notes(times, midi_frames, notes=None):
    """Re-time characters onto sung notes.

    times: per character, (start, end) from Whisper alignment, or None.
    Returns per character (start, end, midi) or None, plus the notes used.
    """
    notes = segment_notes(midi_frames) if notes is None else notes
    N, M = len(times), len(notes)
    if N == 0 or M == 0:
        return [None] * N, notes
    centers = [None if t is None else (t[0] + t[1]) / 2 for t in times]
    # fill unknown centers by interpolation so the band constraint still works
    known = [i for i, c in enumerate(centers) if c is not None]
    if not known:
        return [None] * N, notes
    approx = list(centers)
    for i in range(N):
        if approx[i] is None:
            left = max((k for k in known if k < i), default=None)
            right = min((k for k in known if k > i), default=None)
            approx[i] = centers[left] if right is None else centers[right] if left is None else \
                centers[left] + (centers[right] - centers[left]) * (i - left) / (right - left)
    ns = np.array([n[0] for n in notes])
    ne = np.array([n[1] for n in notes])

    INF = math.inf
    # D[i][j]: best cost having placed i characters using the first j notes
    D = np.full((N + 1, M + 1), INF)
    back = {}
    D[0, :] = np.arange(M + 1) * SKIP_NOTE        # leading notes skipped
    for i in range(N + 1):
        lo_t, hi_t = (approx[i - 1] - WINDOW, approx[i - 1] + WINDOW) if i else (-INF, INF)
        for j in range(M + 1):
            if i == 0:
                continue
            best, arg = INF, None
            # skip note j-1 (unsung)
            if j > 0 and D[i, j - 1] + SKIP_NOTE < best:
                best, arg = D[i, j - 1] + SKIP_NOTE, ("skip",)
            # character i-1 has no note
            if D[i - 1, j] + NO_NOTE < best:
                best, arg = D[i - 1, j] + NO_NOTE, ("none",)
            # character i-1 takes notes j-k .. j-1
            for k in range(1, MAX_MELISMA + 1):
                if j - k < 0:
                    break
                s, e = ns[j - k], ne[j - 1]
                if e < lo_t or s > hi_t:
                    continue
                c = D[i - 1, j - k] + _time_cost((s + e) / 2, centers[i - 1]) + MELISMA * (k - 1)
                if c < best:
                    best, arg = c, ("take", k)
            # characters i-r .. i-1 share note j-1
            if j > 0 and not (ne[j - 1] < lo_t or ns[j - 1] > hi_t):
                for r in range(2, MAX_SHARE + 1):
                    if i - r < 0:
                        break
                    s, e = ns[j - 1], ne[j - 1]
                    step = (e - s) / r
                    c = D[i - r, j - 1] + SHARE * (r - 1)
                    c += sum(_time_cost(s + step * (q + 0.5), centers[i - r + q]) for q in range(r))
                    if c < best:
                        best, arg = c, ("share", r)
            D[i, j] = best
            back[i, j] = arg

    # trailing notes may be skipped
    j = int(np.argmin(D[N, :] + (M - np.arange(M + 1)) * SKIP_NOTE))
    i = N
    out = [None] * N
    while i > 0:
        arg = back.get((i, j))
        if arg is None:
            break
        if arg[0] == "skip":
            j -= 1
        elif arg[0] == "none":
            i -= 1
        elif arg[0] == "take":
            k = arg[1]
            first = notes[j - k]
            out[i - 1] = (round(first[0], 3), round(notes[j - 1][1], 3), first[2])
            i, j = i - 1, j - k
        else:  # share
            r = arg[1]
            s, e, p = notes[j - 1]
            step = (e - s) / r
            for q in range(r):
                out[i - r + q] = (round(s + step * q, 3), round(s + step * (q + 1), 3), p)
            i, j = i - r, j - 1
    return out, notes
