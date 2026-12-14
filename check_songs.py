#!/usr/bin/env python3
"""Check the song folders before registering them. No GPU, no password needed.

    python check_songs.py            # all folders in songs/
    python check_songs.py <name>     # one folder

For each songs/<name>/ it shows what the lyrics parse into and flags likely
problems: a missing audio/video file or lyrics.txt, a folder name that isn't
plain ASCII, too few lyrics for the song's length (often choruses that are
sung again but not written out), repeat marks without a matching block, and
lines with a lot of English.
"""
from lyricsgen.bootstrap import use_venv

use_venv()  # re-run with .venv's Python if started with another one

import re
import struct
import sys
from pathlib import Path

from lyricsgen.cantonese import (CJK, REPEAT_MARKS, SECTION_TAG, clean_lyrics, expand_lyrics,
                                 parse_header, parse_info, read_text, split_header)

ROOT = Path(__file__).resolve().parent
SONGS = ROOT / "songs"
MEDIA_EXT = (".mp4", ".m4a", ".mkv", ".webm", ".mov", ".avi", ".flv",
             ".mp3", ".aac", ".opus", ".ogg", ".wav", ".flac", ".wma")
# Sung Cantopop runs at roughly 1.3-2.5 characters per second of song; much less
# usually means repeated choruses are not written out.
LOW_CHARS_PER_SEC = 1.0


def mp4_info(path):
    """(duration_s, has_audio) for MP4/M4A/MOV files, read from the file header."""
    def boxes(f, start, end):
        pos = start
        while pos + 8 <= end:
            f.seek(pos)
            size, typ = struct.unpack(">I4s", f.read(8))
            hdr = 8
            if size == 1:
                size, hdr = struct.unpack(">Q", f.read(8))[0], 16
            elif size == 0:
                size = end - pos
            if size < hdr:
                return
            yield typ.decode("latin1"), pos + hdr, pos + size
            pos += size

    duration, audio = None, False
    with open(path, "rb") as f:
        f.seek(0, 2)
        end = f.tell()
        for typ, s, e in boxes(f, 0, end):
            if typ != "moov":
                continue
            for t2, s2, e2 in boxes(f, s, e):
                if t2 == "mvhd":
                    f.seek(s2)
                    v = f.read(1)[0]
                    f.seek(s2 + (12 if v == 0 else 20))
                    ts, dur = struct.unpack(">II", f.read(8)) if v == 0 else \
                        struct.unpack(">IQ", f.read(12))
                    duration = dur / ts if ts else None
                elif t2 == "trak":
                    for t3, s3, e3 in boxes(f, s2, e2):
                        if t3 == "mdia":
                            for t4, s4, _ in boxes(f, s3, e3):
                                if t4 == "hdlr":
                                    f.seek(s4 + 8)
                                    audio |= f.read(4) == b"soun"
    return duration, audio


def check(folder: Path):
    problems, notes = [], []
    if not re.fullmatch(r"[a-z0-9_]+", folder.name):
        problems.append("folder name should be lowercase ASCII, digits and _ "
                        "(it becomes the song's permanent ID)")
    files = sorted(f for f in folder.iterdir() if f.is_file())
    media = [f for f in files if f.suffix.lower() in MEDIA_EXT]
    txts = [f for f in files if f.suffix.lower() == ".txt" and f.name.lower() != "info.txt"]
    lyrics = next((f for f in txts if f.name.lower() == "lyrics.txt"), txts[0] if len(txts) == 1 else None)

    duration = None
    if not media:
        problems.append("no audio/video file")
    else:
        if len(media) > 1:
            problems.append(f"{len(media)} media files; keep one")
        m = media[0]
        notes.append(f"media   {m.name}  ({m.stat().st_size / 1e6:.1f} MB)")
        if m.suffix.lower() in (".mp4", ".m4a", ".mov"):
            try:
                duration, audio = mp4_info(m)
                if duration:
                    notes.append(f"length  {int(duration // 60)}:{int(duration % 60):02d}")
                if not audio:
                    problems.append("the video file has no audio track")
            except (OSError, struct.error, IndexError):
                problems.append("couldn't read the video file's header (damaged or incomplete?)")

    if lyrics is None:
        problems.append("no lyrics.txt" if not txts else "several .txt files; name the lyrics one lyrics.txt")
        return problems, notes
    text = read_text(lyrics)
    title, credits = parse_header(text)
    info = folder / "info.txt"
    if info.exists():
        fields, info_credits = parse_info(read_text(info))
        credits = {**credits, **info_credits}
        title = fields.get("title", title)
    phrases = clean_lyrics(text)
    n_chars = sum(map(len, phrases))
    notes.append(f"title   {title or '(none: folder name will be used)'}")
    notes.append("credits " + ("; ".join(f"{r} {'/'.join(n)}" for r, n in credits.items()) or "(none)"))
    notes.append(f"lyrics  {len(phrases)} phrases, {n_chars} characters")
    if phrases:
        notes.append(f"        first: {phrases[0]}   last: {phrases[-1]}")

    if n_chars < 40:
        problems.append(f"only {n_chars} Chinese characters in the lyrics")
    if duration and n_chars and n_chars / duration < LOW_CHARS_PER_SEC:
        problems.append(f"few lyrics for a {int(duration // 60)}:{int(duration % 60):02d} song "
                        f"({n_chars / duration:.1f} characters/s): are repeated choruses written out?")
    if not credits.get("singer"):
        notes.append("        (no singer: add 'singer: ...' to info.txt or use songdb.py set)")

    _, body = split_header(text)
    starts = {ln.strip()[0] for ln in body if ln.strip() and ln.strip()[0] in REPEAT_MARKS}
    for ln in body:
        s = ln.strip()
        if not s or SECTION_TAG.fullmatch(s):
            continue
        marks = {c for c in s if c in REPEAT_MARKS}
        if marks and s[0] not in REPEAT_MARKS:
            if CJK.search(s):
                problems.append(f"repeat mark at the end of a lyric line, ignored: '{s}'. "
                                "If it means 'the chorus is sung again', write the repeat out")
            elif not marks & starts:
                problems.append(f"'{s}' repeats a block that no line starts with")
    for s in expand_lyrics(text):          # only lines that will be treated as sung
        latin = len(re.findall(r"[A-Za-z]", s))
        if latin > 10 and latin > len(CJK.findall(s)):
            notes.append(f"        mostly English, will be skipped: '{s[:40]}'")
    return problems, notes


def main():
    sys.stdout.reconfigure(errors="replace")
    if not SONGS.exists():
        sys.exit(f"No {SONGS} folder.")
    folders = sorted(p for p in SONGS.iterdir() if p.is_dir())
    if len(sys.argv) > 1:
        folders = [p for p in folders if p.name in sys.argv[1:]]
    bad = 0
    for folder in folders:
        problems, notes = check(folder)
        bad += bool(problems)
        print(f"{'!!' if problems else 'OK'}  {folder.name}")
        for n in notes:
            print(f"      {n}")
        for p in problems:
            print(f"   -> {p}")
        print()
    print(f"{len(folders)} song folder(s), {bad} with something to fix.")


if __name__ == "__main__":
    main()
