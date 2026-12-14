#!/usr/bin/env python3
"""Turn songs + plain-text lyrics into per-character (char, tone, note) data in the database.

Put each song in its own folder under songs/:
    songs/<song>/<anything>.mp4   (or .mp3 .m4a .mkv .webm .mov .wav .flac ...)
    songs/<song>/lyrics.txt       (plain lyrics; any single .txt file also works)
    songs/<song>/info.txt         (optional: singer, album, year ... see README)
The folder name is used as the song's ID.

Run:
    python prepare_data.py                      # all stages, all songs
    python prepare_data.py --stage asr          # just one stage
    python prepare_data.py --song king_of_karaoke
    python prepare_data.py --db D:/lyrics.db    # or set LYRICS_DB

Stages (each skips work already done, so an interrupted run resumes):
    register : song, lyrics and credits          -> database
    convert  : extract audio with ffmpeg         -> data/cache/<song>/source.wav (temporary)
    separate : Demucs vocal stem                -> data/cache/<song>/vocals.wav
    asr      : Whisper char timestamps           -> data/cache/<song>/asr.json
    extract  : pitch track + align lyrics        -> database
The database keeps the Whisper output and the pitch track, so data/cache/ can be
deleted once a song is extracted. Editing a lyrics.txt re-aligns that song
from the database without the GPU.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

from lyricsgen import db

ROOT = Path(__file__).resolve().parent
SONGS, CACHE = ROOT / "songs", ROOT / "data/cache"
MEDIA_EXT = (".mp4", ".m4a", ".mkv", ".webm", ".mov", ".avi", ".flv",
             ".mp3", ".aac", ".opus", ".ogg", ".wav", ".flac", ".wma")


def find_songs(only=None):
    """Return (name, media_file, lyrics_file) for each songs/<name>/ folder."""
    songs = []
    for d in sorted(p for p in SONGS.iterdir() if p.is_dir()):
        if only and d.name != only:
            continue
        files = sorted(f for f in d.iterdir() if f.is_file())
        media = [f for f in files if f.suffix.lower() in MEDIA_EXT]
        txts = [f for f in files if f.suffix.lower() == ".txt" and f.name.lower() != "info.txt"]
        lyrics = next((f for f in txts if f.name.lower() == "lyrics.txt"),
                      txts[0] if len(txts) == 1 else None)
        if not media:
            print(f"[skip] {d.name}: no audio/video file")
            continue
        if lyrics is None:
            print(f"[skip] {d.name}: no lyrics.txt" if not txts
                  else f"[skip] {d.name}: several .txt files; name the lyrics one lyrics.txt")
            continue
        if len(media) > 1:
            print(f"[warn] {d.name}: several media files, using {media[0].name}")
        songs.append((d.name, media[0], lyrics))
    return songs


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def device():
    import torch

    if torch.cuda.is_available():
        return "cuda"
    print("[WARN] No CUDA GPU found; running on CPU will be very slow.")
    return "cpu"


def free_gpu():
    import gc
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def has_audio_results(conn, name):
    """True if the database already holds this song's Whisper output and pitch track."""
    sid = db.song_id(conn, name)
    row = sid and conn.execute(
        "SELECT asr_json IS NOT NULL AND pitch_f32 IS NOT NULL AS ok FROM alignments WHERE song_id = ?",
        (sid,)).fetchone()
    return bool(row and row["ok"])


# --- stages ----------------------------------------------------------------
def stage_register(conn, songs):
    """Store song, lyrics and credits. Returns the names whose lyrics changed."""
    from lyricsgen.cantonese import parse_header, parse_info, read_text

    changed = set()
    for name, media, lyrics in songs:
        raw = read_text(lyrics)
        title, header_credits = parse_header(raw)
        info_file = lyrics.parent / "info.txt"
        fields, info_credits = parse_info(read_text(info_file)) if info_file.exists() else ({}, {})

        old = conn.execute("SELECT id, lyrics_raw, source_file, title FROM songs WHERE slug = ?",
                           (name,)).fetchone()
        update = {"lyrics_raw": raw, **fields}
        if not old or old["source_file"] != media.name:
            update.update(source_file=media.name, source_sha256=sha256(media))
        if "title" not in update and not (old and old["title"]):
            update["title"] = title or name
        sid = db.upsert_song(conn, name, **update)
        if old and old["lyrics_raw"] != raw:
            changed.add(name)

        for role, names in info_credits.items():       # info.txt wins
            db.set_credits(conn, sid, role, names)
        for role, names in header_credits.items():     # header only fills gaps
            db.set_credits(conn, sid, role, names, only_if_empty=True)
        conn.commit()
    print(f"[register] {len(songs)} song(s) registered")
    if changed:
        print(f"[register] lyrics changed, will re-align: {', '.join(sorted(changed))}")
    return changed


def stage_convert(conn, songs):
    from lyricsgen.audio import convert_to_wav

    todo = [s for s in songs
            if not has_audio_results(conn, s[0])
            and not (CACHE / s[0] / "vocals.wav").exists()
            and not (CACHE / s[0] / "source.wav").exists()]
    for i, (name, media, _) in enumerate(todo, 1):
        (CACHE / name).mkdir(parents=True, exist_ok=True)
        try:
            convert_to_wav(media, CACHE / name / "source.wav")
            print(f"[convert {i}/{len(todo)}] {name}")
        except RuntimeError as e:
            print(f"[convert {i}/{len(todo)}] {name}: FAILED -- {e}")


def stage_separate(conn, songs, dev):
    import soundfile as sf
    from lyricsgen.audio import SR, load_demucs, separate_vocals

    todo = [s for s in songs
            if not has_audio_results(conn, s[0])
            and not (CACHE / s[0] / "vocals.wav").exists()
            and (CACHE / s[0] / "source.wav").exists()]
    if not todo:
        return
    model = load_demucs(dev)
    for i, (name, _, _) in enumerate(todo, 1):
        t = time.time()
        source = CACHE / name / "source.wav"
        vocals = separate_vocals(model, source, dev)
        sf.write(CACHE / name / "vocals.wav", vocals, SR)
        source.unlink()  # ~50 MB per song; only Demucs needs it
        print(f"[separate {i}/{len(todo)}] {name} ({time.time() - t:.0f}s)")
    del model
    free_gpu()


def stage_asr(conn, songs, dev, whisper_name):
    from lyricsgen.audio import SR, load_audio, load_whisper, transcribe
    from lyricsgen.cantonese import clean_lyrics, read_text

    todo = [s for s in songs
            if not has_audio_results(conn, s[0])
            and (CACHE / s[0] / "vocals.wav").exists()
            and not (CACHE / s[0] / "asr.json").exists()]
    if not todo:
        return
    model = load_whisper(whisper_name, dev)
    for i, (name, _, lyrics) in enumerate(todo, 1):
        t = time.time()
        vocals = load_audio(CACHE / name / "vocals.wav", SR)
        prompt = "，".join(clean_lyrics(read_text(lyrics)))[:100]
        chars = transcribe(model, vocals, prompt)
        (CACHE / name / "asr.json").write_text(
            json.dumps(chars, ensure_ascii=False), encoding="utf-8")
        print(f"[asr {i}/{len(todo)}] {name}: {len(chars)} chars ({time.time() - t:.0f}s)")
    del model
    free_gpu()


def align_song(lyrics_raw, asr, midi_frames):
    """Pure function: lyrics + ASR + pitch frames -> (phrases, match_ratio, pitched_ratio)."""
    from lyricsgen.align import align
    from lyricsgen.audio import note_of
    from lyricsgen.cantonese import clean_lyrics, jyutping_of, tone, tone_class

    lines = clean_lyrics(lyrics_raw)
    lyric_jp = [jp for line in lines for jp in jyutping_of(line)]
    asr_jp = jyutping_of("".join(c for c, _, _ in asr)) if asr else []
    times, ratio = align(lyric_jp, asr_jp, [(s, e) for _, s, e in asr])

    k, phrases, pitched = 0, [], 0
    for line in lines:
        chars = []
        for ch in line:
            jp, t = lyric_jp[k], times[k]
            note = note_of(midi_frames, *t) if t else None
            pitched += note is not None
            chars.append({"c": ch, "jp": jp, "tone": tone(jp), "cls": tone_class(jp),
                          "start": round(t[0], 3) if t else None,
                          "end": round(t[1], 3) if t else None, "midi": note})
            k += 1
        phrases.append({"text": line, "chars": chars})
    return phrases, ratio, pitched / max(1, k)


def stage_extract(conn, songs, dev, whisper_name, force, changed):
    import numpy as np
    from lyricsgen.audio import HOP, SR, load_audio, pitch_track

    for i, (name, _, _) in enumerate(songs, 1):
        sid = db.song_id(conn, name)
        done = conn.execute("SELECT 1 FROM phrases WHERE song_id = ? LIMIT 1", (sid,)).fetchone()
        if done and not force and name not in changed:
            continue

        asr_file = CACHE / name / "asr.json"
        asr = (json.loads(asr_file.read_text(encoding="utf-8")) if asr_file.exists()
               else db.load_asr(conn, sid))
        if asr is None:
            continue  # not through the asr stage yet

        new_pitch = None
        stored = db.load_pitch(conn, sid)
        if stored is not None:
            midi = np.frombuffer(stored.tobytes(), dtype=np.float32)
        elif (CACHE / name / "vocals.wav").exists():
            midi = new_pitch = pitch_track(load_audio(CACHE / name / "vocals.wav", SR), dev)
        else:
            print(f"[extract] {name}: no pitch in database and no vocals.wav; run the earlier stages")
            continue

        raw = conn.execute("SELECT lyrics_raw FROM songs WHERE id = ?", (sid,)).fetchone()[0]
        phrases, ratio, pitched = align_song(raw, asr, midi)
        db.save_alignment(conn, sid, phrases, round(ratio, 3), round(pitched, 3),
                          whisper_model=whisper_name if asr_file.exists() else None,
                          asr=asr if asr_file.exists() else None,
                          pitch=new_pitch)
        db.upsert_song(conn, name, duration_s=round(len(midi) * HOP / SR, 1))
        conn.commit()
        n = sum(len(p["chars"]) for p in phrases)
        flag = "" if ratio >= 0.5 else "  <-- low match: check the lyrics file"
        print(f"[extract {i}/{len(songs)}] {name}: matched {ratio:.0%}, "
              f"pitched {pitched:.0%} of {n} chars{flag}")


def main():
    # Windows consoles may not be UTF-8; never crash on printing a song name.
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["all", "register", "convert", "separate", "asr", "extract"],
                    default="all")
    ap.add_argument("--song", help="process only this song (its folder name)")
    ap.add_argument("--db", help="database file (default: $LYRICS_DB or data/lyrics.db)")
    ap.add_argument("--whisper-model", default="large-v3")
    ap.add_argument("--force", action="store_true", help="redo the extract stage")
    args = ap.parse_args()

    if not SONGS.exists():
        SONGS.mkdir(parents=True)
        print(f"Created {SONGS}. Add one folder per song (video/audio + lyrics.txt) and run again.")
        return
    songs = find_songs(args.song)
    if not songs:
        print(f"No songs found in {SONGS}.")
        return
    conn = db.connect(args.db)
    print(f"{len(songs)} song(s) found. Database: {args.db or db.default_path()}")

    changed = stage_register(conn, songs)
    if args.stage == "register":
        return
    if args.stage in ("all", "convert"):
        stage_convert(conn, songs)
    dev = device()
    if args.stage in ("all", "separate"):
        stage_separate(conn, songs, dev)
    if args.stage in ("all", "asr"):
        stage_asr(conn, songs, dev, args.whisper_model)
    if args.stage in ("all", "extract"):
        stage_extract(conn, songs, dev, args.whisper_model, args.force, changed)


if __name__ == "__main__":
    main()
