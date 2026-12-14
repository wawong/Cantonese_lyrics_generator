#!/usr/bin/env python3
"""Turn songs + plain-text lyrics into per-character (char, tone, note) data in the database.

Put each song in its own folder under songs/:
    songs/<song>/<anything>.mp4   (or .mp3 .m4a .mkv .webm .mov .wav .flac ...)
    songs/<song>/lyrics.txt       (plain lyrics; any single .txt file also works)
    songs/<song>/info.txt         (optional: singer, album, year ... see README)
The folder name is used as the song's ID.

Run:
    python prepare_data.py --stage register     # any PC: store songs (no GPU, no torch)
    python prepare_data.py                      # GPU PC: all audio stages
    python prepare_data.py --song king_of_karaoke

Stages (each skips work already done, so an interrupted run resumes):
    register : song, lyrics, credits -> database;  audio -> audio/<song>.enc (encrypted)
               (only on a PC that has the songs/ folder)
    convert  : decrypt audio, decode with ffmpeg   -> data/cache/<song>/source.wav (temporary)
    separate : Demucs vocal stem                  -> data/cache/<song>/vocals.wav
    asr      : Whisper char timestamps             -> data/cache/<song>/asr.json
    extract  : pitch track + align lyrics          -> database
The audio stages read the song list and lyrics from the database and the audio
from audio/*.enc, so the GPU PC needs only the repo (lyrics.db.enc + audio/),
not the songs/ folder. data/cache/ can be deleted once a song is extracted.
"""
from lyricsgen.bootstrap import use_venv

use_venv()  # re-run with .venv's Python if started with another one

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


def lyrics_of(conn, name):
    return conn.execute("SELECT lyrics_raw FROM songs WHERE slug = ?", (name,)).fetchone()[0] or ""


# --- stages ----------------------------------------------------------------
def stage_register(conn, songs):
    """Store song, lyrics, credits and encrypted audio. Returns the names whose lyrics changed."""
    from lyricsgen import audiostore
    from lyricsgen.cantonese import parse_header, parse_info, read_text

    changed = set()
    for name, media, lyrics in songs:
        raw = read_text(lyrics)
        title, header_credits = parse_header(raw)
        info_file = lyrics.parent / "info.txt"
        fields, info_credits = parse_info(read_text(info_file)) if info_file.exists() else ({}, {})

        old = conn.execute("SELECT id, lyrics_raw, source_file, source_sha256, title FROM songs "
                           "WHERE slug = ?", (name,)).fetchone()
        update = {"lyrics_raw": raw, **fields}
        new_media = not old or old["source_file"] != media.name
        if new_media:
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

        if new_media or not audiostore.is_packed(conn, name, ROOT):
            rel, size = audiostore.pack(conn, name, media, ROOT)
            print(f"[register] {name}: audio -> {rel} ({size / 1e6:.1f} MB, encrypted)")
        conn.commit()
    print(f"[register] {len(songs)} song(s) registered")
    if changed:
        print(f"[register] lyrics changed, will re-align: {', '.join(sorted(changed))}")
    return changed


def stage_convert(conn, names):
    from lyricsgen import audiostore
    from lyricsgen.ffmpeg import convert_to_wav

    todo = [n for n in names
            if not has_audio_results(conn, n)
            and not (CACHE / n / "vocals.wav").exists()
            and not (CACHE / n / "source.wav").exists()]
    for i, name in enumerate(todo, 1):
        packed = None
        try:
            packed = audiostore.unpack(conn, name, CACHE / name, ROOT)
            convert_to_wav(packed, CACHE / name / "source.wav")
            print(f"[convert {i}/{len(todo)}] {name}")
        except (RuntimeError, FileNotFoundError, ValueError) as e:
            print(f"[convert {i}/{len(todo)}] {name}: FAILED -- {e}")
        finally:
            if packed:
                packed.unlink(missing_ok=True)


def stage_separate(conn, names, dev):
    import soundfile as sf
    from lyricsgen.audio import SR, load_demucs, separate_vocals

    todo = [n for n in names
            if not has_audio_results(conn, n)
            and not (CACHE / n / "vocals.wav").exists()
            and (CACHE / n / "source.wav").exists()]
    if not todo:
        return
    model = load_demucs(dev)
    for i, name in enumerate(todo, 1):
        t = time.time()
        source = CACHE / name / "source.wav"
        vocals = separate_vocals(model, source, dev)
        sf.write(CACHE / name / "vocals.wav", vocals, SR)
        source.unlink()  # ~50 MB per song; only Demucs needs it
        print(f"[separate {i}/{len(todo)}] {name} ({time.time() - t:.0f}s)")
    del model
    free_gpu()


def stage_asr(conn, names, dev, whisper_name):
    from lyricsgen.audio import SR, load_audio, load_whisper, transcribe
    from lyricsgen.cantonese import clean_lyrics

    todo = [n for n in names
            if not has_audio_results(conn, n)
            and (CACHE / n / "vocals.wav").exists()
            and not (CACHE / n / "asr.json").exists()]
    if not todo:
        return
    model = load_whisper(whisper_name, dev)
    for i, name in enumerate(todo, 1):
        t = time.time()
        vocals = load_audio(CACHE / name / "vocals.wav", SR)
        prompt = "，".join(clean_lyrics(lyrics_of(conn, name)))[:100]
        chars = transcribe(model, vocals, prompt)
        (CACHE / name / "asr.json").write_text(
            json.dumps(chars, ensure_ascii=False), encoding="utf-8")
        print(f"[asr {i}/{len(todo)}] {name}: {len(chars)} chars ({time.time() - t:.0f}s)")
    del model
    free_gpu()


def align_song(lyrics_raw, asr, midi_frames):
    """Pure function: lyrics + ASR + pitch frames -> (phrases, match_ratio, pitched_ratio).

    Whisper gives rough per-character times; snap_to_notes then moves each
    character onto the sung notes found in the pitch track, which also reveals
    the rests between musical phrases.
    """
    from lyricsgen.align import align
    from lyricsgen.cantonese import clean_lyrics, jyutping_of, tone, tone_class
    from lyricsgen.notes import note_of, snap_to_notes

    lines = clean_lyrics(lyrics_raw)
    lyric_jp = [jp for line in lines for jp in jyutping_of(line)]
    asr_jp = jyutping_of("".join(c for c, _, _ in asr)) if asr else []
    times, ratio = align(lyric_jp, asr_jp, [(s, e) for _, s, e in asr])
    snapped, _ = snap_to_notes(times, midi_frames)

    k, phrases, pitched = 0, [], 0
    for line in lines:
        chars = []
        for ch in line:
            jp = lyric_jp[k]
            if snapped[k]:
                start, end, note = snapped[k]
            elif times[k]:
                (start, end), note = times[k], note_of(midi_frames, *times[k])
            else:
                start = end = note = None
            pitched += note is not None
            chars.append({"c": ch, "jp": jp, "tone": tone(jp), "cls": tone_class(jp),
                          "start": round(start, 3) if start is not None else None,
                          "end": round(end, 3) if end is not None else None, "midi": note})
            k += 1
        phrases.append({"text": line, "chars": chars})
    return phrases, ratio, pitched / max(1, k)


def stage_extract(conn, names, dev, whisper_name, force, changed):
    import numpy as np
    from lyricsgen.notes import HOP, SR

    for i, name in enumerate(names, 1):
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
            from lyricsgen.audio import load_audio, pitch_track  # needs torch

            midi = new_pitch = pitch_track(load_audio(CACHE / name / "vocals.wav", SR), dev)
        else:
            print(f"[extract] {name}: no pitch in database and no vocals.wav; run the earlier stages")
            continue

        phrases, ratio, pitched = align_song(lyrics_of(conn, name), asr, midi)
        db.save_alignment(conn, sid, phrases, round(ratio, 3), round(pitched, 3),
                          whisper_model=whisper_name if asr_file.exists() else None,
                          asr=asr if asr_file.exists() else None,
                          pitch=new_pitch)
        db.upsert_song(conn, name, duration_s=round(len(midi) * HOP / SR, 1))
        conn.commit()
        n = sum(len(p["chars"]) for p in phrases)
        flag = "" if ratio >= 0.5 else "  <-- low match: check the lyrics file"
        print(f"[extract {i}/{len(names)}] {name}: matched {ratio:.0%}, "
              f"pitched {pitched:.0%} of {n} chars{flag}")


def main():
    # Windows consoles may not be UTF-8; never crash on printing a song name.
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["all", "register", "convert", "separate", "asr", "extract"],
                    default="all")
    ap.add_argument("--song", help="process only this song (its folder name)")
    ap.add_argument("--db", help="database file (default: $LYRICS_DB or lyrics.db.enc)")
    ap.add_argument("--whisper-model", default="large-v3")
    ap.add_argument("--force", action="store_true", help="redo the extract stage")
    args = ap.parse_args()

    conn = db.connect(args.db)
    print(f"Database: {db.resolve(args.db)}")

    changed = set()
    on_disk = find_songs(args.song) if SONGS.exists() else []
    if on_disk:
        changed = stage_register(conn, on_disk)
    elif args.stage == "register":
        print(f"Nothing to register: no song folders in {SONGS}.")
    if args.stage == "register":
        return

    names = [r["slug"] for r in conn.execute(
        "SELECT slug FROM songs WHERE (? IS NULL OR slug = ?) ORDER BY slug", (args.song, args.song))]
    if not names:
        print("No songs in the database. Register some first (prepare_data.py --stage register).")
        return
    print(f"{len(names)} song(s) in the database.")

    # Songs whose Whisper output and pitch track are already stored can be
    # (re-)extracted without the GPU; only new songs need PyTorch.
    need_gpu = [n for n in names if not has_audio_results(conn, n)]
    try:
        import torch  # noqa: F401
        have_torch = True
    except ImportError:
        have_torch = False
    if need_gpu and not have_torch:
        print(f"PyTorch is not installed here, so {len(need_gpu)} new song(s) can't be processed "
              "(run prepare_data.py on the GPU PC). Re-extracting the others from the database.")
        names = [n for n in names if n not in need_gpu]
        if args.stage not in ("all", "extract") or not names:
            return

    if have_torch and args.stage in ("all", "convert"):
        stage_convert(conn, names)
    dev = device() if have_torch else "cpu"
    if have_torch and args.stage in ("all", "separate"):
        stage_separate(conn, names, dev)
    if have_torch and args.stage in ("all", "asr"):
        stage_asr(conn, names, dev, args.whisper_model)
    if args.stage in ("all", "extract"):
        stage_extract(conn, names, dev, args.whisper_model, args.force, changed)


if __name__ == "__main__":
    main()
