#!/usr/bin/env python3
"""Turn songs + plain-text lyrics into per-character (char, tone, note) training data.

Put each song in its own folder under songs/:
    songs/<song>/<anything>.mp4   (or .mp3 .m4a .mkv .webm .mov .wav .flac ...)
    songs/<song>/lyrics.txt       (plain lyrics; any single .txt file also works)
The folder name is used as the song's ID.

Run:
    python prepare_data.py               # all stages, all songs
    python prepare_data.py --stage asr   # just one stage
    python prepare_data.py --song "<song>"

The stages run separately so only one big model is on the GPU at a time.
Results are cached in data/cache/<song>/, so an interrupted run resumes where it stopped:
    convert  : extract audio with ffmpeg        -> source.wav (deleted after separation)
    separate : Demucs vocal stem               -> vocals.wav
    asr      : Whisper char timestamps          -> asr.json
    extract  : align lyrics + per-char pitch    -> data/processed/<song>.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SONGS, CACHE, OUT = ROOT / "songs", ROOT / "data/cache", ROOT / "data/processed"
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
        txts = [f for f in files if f.suffix.lower() == ".txt"]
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


def stage_convert(songs):
    from lyricsgen.audio import convert_to_wav

    todo = [s for s in songs
            if not (CACHE / s[0] / "vocals.wav").exists()
            and not (CACHE / s[0] / "source.wav").exists()]
    for i, (name, media, _) in enumerate(todo, 1):
        (CACHE / name).mkdir(parents=True, exist_ok=True)
        try:
            convert_to_wav(media, CACHE / name / "source.wav")
            print(f"[convert {i}/{len(todo)}] {name}")
        except RuntimeError as e:
            print(f"[convert {i}/{len(todo)}] {name}: FAILED -- {e}")


def stage_separate(songs, dev):
    import soundfile as sf
    from lyricsgen.audio import SR, load_demucs, separate_vocals

    todo = [s for s in songs
            if not (CACHE / s[0] / "vocals.wav").exists()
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


def stage_asr(songs, dev, whisper_name):
    from lyricsgen.audio import SR, load_audio, load_whisper, transcribe
    from lyricsgen.cantonese import clean_lyrics, read_text

    todo = [s for s in songs
            if (CACHE / s[0] / "vocals.wav").exists() and not (CACHE / s[0] / "asr.json").exists()]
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


def stage_extract(songs, dev, force):
    from lyricsgen.align import align
    from lyricsgen.audio import SR, load_audio, note_of, pitch_track
    from lyricsgen.cantonese import clean_lyrics, jyutping_of, read_text, tone, tone_class

    OUT.mkdir(parents=True, exist_ok=True)
    for i, (name, _, lyrics) in enumerate(songs, 1):
        out = OUT / f"{name}.json"
        asr_file = CACHE / name / "asr.json"
        if not asr_file.exists() or (out.exists() and not force):
            continue
        lines = clean_lyrics(read_text(lyrics))
        flat = "".join(lines)
        lyric_jp = [jp for line in lines for jp in jyutping_of(line)]
        asr = json.loads(asr_file.read_text(encoding="utf-8"))
        asr_jp = jyutping_of("".join(c for c, _, _ in asr)) if asr else []
        times, ratio = align(lyric_jp, asr_jp, [(s, e) for _, s, e in asr])

        midi = pitch_track(load_audio(CACHE / name / "vocals.wav", SR), dev)
        k, out_lines, voiced = 0, [], 0
        for line in lines:
            chars = []
            for ch in line:
                jp, t = lyric_jp[k], times[k]
                note = note_of(midi, *t) if t else None
                voiced += note is not None
                chars.append({
                    "c": ch, "jp": jp, "tone": tone(jp), "cls": tone_class(jp),
                    "start": round(t[0], 3) if t else None,
                    "end": round(t[1], 3) if t else None,
                    "midi": note,
                })
                k += 1
            out_lines.append({"text": line, "chars": chars})
        out.write_text(json.dumps({
            "song": name,
            "match_ratio": round(ratio, 3),
            "pitched_ratio": round(voiced / max(1, len(flat)), 3),
            "lines": out_lines,
        }, ensure_ascii=False, indent=1), encoding="utf-8")
        flag = "" if ratio >= 0.5 else "  <-- low match: check the lyrics file"
        print(f"[extract {i}/{len(songs)}] {name}: matched {ratio:.0%}, "
              f"pitched {voiced}/{len(flat)} chars{flag}")


def main():
    # Windows consoles may not be UTF-8; never crash on printing a song name.
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["all", "convert", "separate", "asr", "extract"],
                    default="all")
    ap.add_argument("--song", help="process only this song (file name without extension)")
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
    print(f"{len(songs)} song(s) found.")
    if args.stage in ("all", "convert"):
        stage_convert(songs)
    dev = device()
    if args.stage in ("all", "separate"):
        stage_separate(songs, dev)
    if args.stage in ("all", "asr"):
        stage_asr(songs, dev, args.whisper_model)
    if args.stage in ("all", "extract"):
        stage_extract(songs, dev, args.force)


if __name__ == "__main__":
    main()
