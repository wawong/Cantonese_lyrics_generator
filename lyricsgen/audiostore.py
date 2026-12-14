"""Encrypted per-song audio files committed to the repo: audio/<slug>.enc.

Only the audio is kept. A video's audio track is copied out losslessly into
.mka; audio files are stored as they are. Each file is encrypted with the
database's audio key, so it can only be read with the database password.
"""
import hashlib
import os
import tempfile
from pathlib import Path

from . import db, vault
from .ffmpeg import extract_audio_track

VIDEO_EXT = {".mp4", ".mkv", ".webm", ".mov", ".avi", ".flv"}
AUDIO_DIR = "audio"


def pack(conn, slug, media: Path, root: Path) -> tuple[str, int]:
    """Encrypt a song's audio into audio/<slug>.enc and record it. Returns (path, bytes)."""
    media = Path(media)
    data, ext = None, media.suffix.lower()
    if ext in VIDEO_EXT:
        try:
            with tempfile.TemporaryDirectory() as td:
                tmp = Path(td) / "audio.mka"
                extract_audio_track(media, tmp)
                data, ext = tmp.read_bytes(), ".mka"
        except RuntimeError as e:  # no ffmpeg here: keep the whole video; the GPU PC decodes it
            print(f"[register] {slug}: storing the whole video ({e.args[0].splitlines()[0]})")
            data, ext = None, media.suffix.lower()
    if data is None:
        data = media.read_bytes()

    rel = f"{AUDIO_DIR}/{slug}.enc"
    out = root / rel
    out.parent.mkdir(parents=True, exist_ok=True)
    blob = vault.encrypt_blob(data, db.audio_key(conn))
    tmp_out = out.with_name(out.name + ".tmp")
    tmp_out.write_bytes(blob)
    os.replace(tmp_out, out)
    db.upsert_song(conn, slug, audio_file=rel, audio_ext=ext,
                   audio_sha256=hashlib.sha256(data).hexdigest())
    return rel, len(blob)


def unpack(conn, slug, dest_dir: Path, root: Path) -> Path:
    """Decrypt a song's audio to dest_dir/packed<ext> and return its path."""
    row = conn.execute("SELECT audio_file, audio_ext, audio_sha256 FROM songs WHERE slug = ?",
                       (slug,)).fetchone()
    if not row or not row["audio_file"]:
        raise FileNotFoundError(f"{slug}: no audio stored in the database")
    src = root / row["audio_file"]
    if not src.exists():
        raise FileNotFoundError(f"{slug}: {row['audio_file']} is missing (git pull?)")
    data = vault.decrypt_blob(src.read_bytes(), db.audio_key(conn))
    if hashlib.sha256(data).hexdigest() != row["audio_sha256"]:
        raise ValueError(f"{slug}: {row['audio_file']} does not match the database (stale file?)")
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    out = dest_dir / f"packed{row['audio_ext']}"
    out.write_bytes(data)
    return out


def is_packed(conn, slug, root: Path) -> bool:
    row = conn.execute("SELECT audio_file FROM songs WHERE slug = ?", (slug,)).fetchone()
    return bool(row and row["audio_file"] and (root / row["audio_file"]).exists())
