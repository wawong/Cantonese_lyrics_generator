"""Turn phrases from the database into text prompts for the language model.

Example prompt (the model learns to write the 歌詞 line):

    上句：我唱得不夠動人你別皺眉
    字數：9
    音高：0 2 4 5 1 | 5 6 4 5
    走向：· +2 +2 +1 -4 | +4 0 -1 +1
    時值：長 中 中 短 長 | 中 短 短 中
    歌詞：我願意和你約定至死

音高 = semitones above the lowest note of the phrase; 走向 = step from the previous
note; 時值 = 短/中/長 duration; | = a rest (breath) between two notes, across which
the tone-melody rule doesn't apply; ? = pitch unknown. Uses only the standard library.
"""
import hashlib
import math

from .db import song_phrases, training_songs

MIN_CHARS, MAX_CHARS = 2, 30
MIN_PITCHED = 0.8   # fraction of a phrase's notes that must have a pitch
SHORT, LONG = 0.25, 0.6  # seconds
REST = 0.15              # seconds of silence shown as a rest (|)


def _ok(m):
    return m is not None and not (isinstance(m, float) and math.isnan(m))


def rests_of(starts, ends, rest=REST):
    """rests[i] is True when there is a rest just before note i."""
    out = [False] * len(starts)
    for i in range(1, len(starts)):
        if _ok(starts[i]) and _ok(ends[i - 1]) and starts[i] - ends[i - 1] >= rest:
            out[i] = True
    return out


def melody_lines(midis, durations, rests=None):
    pitched = [m for m in midis if _ok(m)]
    low = min(pitched) if pitched else 0
    height, step, prev = [], [], None
    for m in midis:
        if not _ok(m):
            height.append("?")
            step.append("?")
            continue
        height.append(str(round(m - low)))
        if prev is None:
            step.append("·")
        else:
            d = max(-12, min(12, round(m - prev)))
            step.append(f"{d:+d}" if d else "0")
        prev = m
    dur = ["?" if d is None else "短" if d < SHORT else "長" if d > LONG else "中" for d in durations]

    def join(tokens):
        if not rests:
            return " ".join(tokens)
        return " ".join(("| " if rests[i] else "") + t for i, t in enumerate(tokens))

    return join(height), join(step), join(dur)


def make_prompt(prev_text, midis, durations, rests=None):
    h, s, d = melody_lines(midis, durations, rests)
    return (f"上句：{prev_text or '無'}\n字數：{len(midis)}\n"
            f"音高：{h}\n走向：{s}\n時值：{d}\n歌詞：")


def song_examples(conn, sid):
    out, prev = [], None
    for text, syl in song_phrases(conn, sid):
        midis = [r["midi"] for r in syl]
        starts = [r["start_s"] for r in syl]
        ends = [r["end_s"] for r in syl]
        durs = [(e - s) if _ok(s) and _ok(e) else None for s, e in zip(starts, ends)]
        rests = rests_of(starts, ends)
        n_ok = sum(_ok(m) for m in midis)
        if MIN_CHARS <= len(syl) <= MAX_CHARS and n_ok >= MIN_PITCHED * len(syl):
            out.append({
                "song_id": sid,
                "prompt": make_prompt(prev, midis, durs, rests),
                "target": text,
                "midis": midis,
                "starts": starts,
                "ends": ends,
            })
        prev = text
    return out


def split_songs(songs, val_fraction=0.1):
    """Deterministic split by song (never by phrase, so val songs are truly unseen)."""
    order = sorted(songs, key=lambda s: hashlib.sha1(s["slug"].encode()).hexdigest())
    n_val = 0 if len(order) < 2 else max(1, round(len(order) * val_fraction))
    return {s["id"]: ("val" if i < n_val else "train") for i, s in enumerate(order)}


def build(conn, min_match=0.5, val_fraction=0.1):
    """Returns (train_examples, val_examples, {song_id: split})."""
    songs = training_songs(conn, min_match)
    splits = split_songs(songs, val_fraction)
    train, val = [], []
    for s in songs:
        (val if splits[s["id"]] == "val" else train).extend(song_examples(conn, s["id"]))
    return train, val, splits
