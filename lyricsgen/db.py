"""SQLite store for songs, credits, aligned notes and training runs.

The database location is set by (in order):
  1. a --db command-line option,
  2. the LYRICS_DB environment variable,
  3. lyrics.db.enc in the repo folder (encrypted, committed).
Relative paths are always taken from the repo folder, whatever the current directory.
A path ending in .enc is password-encrypted (see vault.py); any other path is a
plain SQLite file.
Uses only the standard library.
"""
import json
import os
import sqlite3
from array import array
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROLES = ("singer", "composer", "lyricist", "arranger", "producer")
SCHEMA_VERSION = 3
# Columns added after version 1: (table, column, type)
MIGRATIONS = [("songs", "audio_file", "TEXT"), ("songs", "audio_ext", "TEXT"),
              ("songs", "audio_sha256", "TEXT")]

SCHEMA = """
CREATE TABLE IF NOT EXISTS people (
    id       INTEGER PRIMARY KEY,
    name     TEXT NOT NULL UNIQUE,
    name_en  TEXT,
    notes    TEXT
);
CREATE TABLE IF NOT EXISTS songs (
    id             INTEGER PRIMARY KEY,
    slug           TEXT NOT NULL UNIQUE,      -- folder name under songs/
    title          TEXT,
    album          TEXT,
    year           INTEGER,
    source_file    TEXT,                      -- original media file name
    source_sha256  TEXT,
    duration_s     REAL,
    lyrics_raw     TEXT,                      -- lyrics.txt exactly as provided
    audio_file     TEXT,                      -- encrypted audio, relative to the repo (audio/<slug>.enc)
    audio_ext      TEXT,                      -- format inside it: .mka / .mp3 / .m4a ...
    audio_sha256   TEXT,                      -- of the decrypted audio, to verify it
    excluded       INTEGER NOT NULL DEFAULT 0,-- 1 = skip in training
    notes          TEXT,
    added_at       TEXT DEFAULT (datetime('now')),
    updated_at     TEXT DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS credits (
    song_id    INTEGER NOT NULL REFERENCES songs(id) ON DELETE CASCADE,
    person_id  INTEGER NOT NULL REFERENCES people(id),
    role       TEXT NOT NULL CHECK (role IN ('singer','composer','lyricist','arranger','producer')),
    ord        INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (song_id, role, person_id)
);
CREATE TABLE IF NOT EXISTS alignments (          -- one per song: output of prepare_data.py
    song_id          INTEGER PRIMARY KEY REFERENCES songs(id) ON DELETE CASCADE,
    match_ratio      REAL,
    pitched_ratio    REAL,
    whisper_model    TEXT,
    asr_json         TEXT,     -- [[char, start, end], ...] from Whisper
    pitch_f32        BLOB,     -- MIDI pitch per 10 ms frame (float32, NaN = unvoiced)
    processed_at     TEXT DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS phrases (
    id       INTEGER PRIMARY KEY,
    song_id  INTEGER NOT NULL REFERENCES songs(id) ON DELETE CASCADE,
    idx      INTEGER NOT NULL,
    text     TEXT NOT NULL,
    UNIQUE (song_id, idx)
);
CREATE TABLE IF NOT EXISTS syllables (           -- one per sung character
    phrase_id   INTEGER NOT NULL REFERENCES phrases(id) ON DELETE CASCADE,
    idx         INTEGER NOT NULL,
    char        TEXT NOT NULL,
    jyutping    TEXT,
    tone        INTEGER,
    tone_class  INTEGER,       -- 0243 level
    start_s     REAL,
    end_s       REAL,
    midi        REAL,          -- sung pitch, NULL if unknown
    PRIMARY KEY (phrase_id, idx)
);
CREATE TABLE IF NOT EXISTS training_runs (
    id            INTEGER PRIMARY KEY,
    started_at    TEXT DEFAULT (datetime('now')),
    finished_at   TEXT,
    status        TEXT NOT NULL DEFAULT 'running',   -- running / done / failed
    base_model    TEXT,
    params_json   TEXT,
    metrics_json  TEXT,
    output_dir    TEXT,
    n_songs       INTEGER,
    n_phrases     INTEGER,
    notes         TEXT
);
CREATE TABLE IF NOT EXISTS training_run_songs (
    run_id   INTEGER NOT NULL REFERENCES training_runs(id) ON DELETE CASCADE,
    song_id  INTEGER NOT NULL REFERENCES songs(id) ON DELETE CASCADE,
    split    TEXT NOT NULL CHECK (split IN ('train','val')),
    PRIMARY KEY (run_id, song_id)
);
CREATE TABLE IF NOT EXISTS training_samples (     -- lyrics generated when a run was scored
    run_id   INTEGER NOT NULL REFERENCES training_runs(id) ON DELETE CASCADE,
    idx      INTEGER NOT NULL,
    song_id  INTEGER REFERENCES songs(id) ON DELETE SET NULL,
    prompt   TEXT,      -- the melody as the model saw it
    real     TEXT,      -- the real lyrics for that melody
    raw      TEXT,      -- generated without tone steering
    steered  TEXT,      -- generated with tone steering
    PRIMARY KEY (run_id, idx)
);
CREATE TABLE IF NOT EXISTS settings (
    key    TEXT PRIMARY KEY,
    value  BLOB
);
CREATE INDEX IF NOT EXISTS idx_credits_person ON credits(person_id);
CREATE INDEX IF NOT EXISTS idx_phrases_song ON phrases(song_id);
"""


DEFAULT_DB = "lyrics.db.enc"   # encrypted, committed to the repo


def resolve(path=None) -> Path:
    """The database path. Relative paths are taken from the repo folder, not the current directory."""
    p = Path(path or os.environ.get("LYRICS_DB") or DEFAULT_DB).expanduser()
    return p if p.is_absolute() else (ROOT / p).resolve()


def default_path() -> Path:
    return resolve()


def is_encrypted(path) -> bool:
    return Path(path).suffix == ".enc"


def _init(conn):
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    if conn.execute("PRAGMA user_version").fetchone()[0] < SCHEMA_VERSION:
        for table, col, typ in MIGRATIONS:
            cols = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}
            if col not in cols:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {typ}")
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        conn.commit()
    return conn


def connect(path=None) -> sqlite3.Connection:
    """Open the database. A path ending in .enc is password-encrypted (see vault.py).

    Encrypted databases live in memory; every conn.commit() re-encrypts them to disk.
    """
    if str(path) == ":memory:":
        return _init(sqlite3.connect(":memory:"))
    path = resolve(path)
    if is_encrypted(path):
        from .vault import open_encrypted

        conn = _init(open_encrypted(path))
        conn.save()  # persists the schema of a new database; a no-op otherwise
        return conn
    path.parent.mkdir(parents=True, exist_ok=True)
    return _init(sqlite3.connect(str(path)))


# --- songs & credits -------------------------------------------------------
SONG_FIELDS = ("title", "album", "year", "source_file", "source_sha256",
               "duration_s", "lyrics_raw", "audio_file", "audio_ext", "audio_sha256",
               "excluded", "notes")


def audio_key(conn) -> bytes:
    """Random key for the encrypted audio files, stored inside the database."""
    row = conn.execute("SELECT value FROM settings WHERE key = 'audio_key'").fetchone()
    if row:
        return bytes(row["value"])
    key = os.urandom(32)
    conn.execute("INSERT INTO settings (key, value) VALUES ('audio_key', ?)", (key,))
    return key


def song_id(conn, slug):
    row = conn.execute("SELECT id FROM songs WHERE slug = ?", (slug,)).fetchone()
    return row["id"] if row else None


def upsert_song(conn, slug, **fields) -> int:
    bad = set(fields) - set(SONG_FIELDS)
    if bad:
        raise ValueError(f"unknown song field(s): {', '.join(sorted(bad))}")
    row = conn.execute("SELECT * FROM songs WHERE slug = ?", (slug,)).fetchone()
    if row is None:
        cols = ["slug", *fields]
        conn.execute(f"INSERT INTO songs ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                     (slug, *fields.values()))
        return song_id(conn, slug)
    sid = row["id"]
    # Only write real changes, so an unchanged encrypted database is not rewritten.
    fields = {k: v for k, v in fields.items() if row[k] != v}
    if fields:
        sets = ", ".join(f"{k} = ?" for k in fields)
        conn.execute(f"UPDATE songs SET {sets}, updated_at = datetime('now') WHERE id = ?",
                     (*fields.values(), sid))
    return sid


def person_id(conn, name) -> int:
    name = name.strip()
    conn.execute("INSERT OR IGNORE INTO people (name) VALUES (?)", (name,))
    return conn.execute("SELECT id FROM people WHERE name = ?", (name,)).fetchone()["id"]


def set_credits(conn, sid, role, names, only_if_empty=False):
    """Replace the people credited for one role. only_if_empty keeps existing credits."""
    if role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}")
    current = [r["name"] for r in conn.execute(
        """SELECT p.name FROM credits c JOIN people p ON p.id = c.person_id
           WHERE c.song_id = ? AND c.role = ? ORDER BY c.ord""", (sid, role))]
    if (only_if_empty and current) or current == [n.strip() for n in names if n.strip()]:
        return
    conn.execute("DELETE FROM credits WHERE song_id = ? AND role = ?", (sid, role))
    for i, name in enumerate(n for n in names if n.strip()):
        conn.execute("INSERT OR IGNORE INTO credits (song_id, person_id, role, ord) VALUES (?,?,?,?)",
                     (sid, person_id(conn, name), role, i))


def credits_of(conn, sid) -> dict:
    out = {r: [] for r in ROLES}
    for row in conn.execute("""SELECT c.role, p.name FROM credits c JOIN people p ON p.id = c.person_id
                               WHERE c.song_id = ? ORDER BY c.role, c.ord""", (sid,)):
        out[row["role"]].append(row["name"])
    return out


# --- alignment results -----------------------------------------------------
def save_alignment(conn, sid, phrases, match_ratio, pitched_ratio,
                   whisper_model=None, asr=None, pitch=None):
    """Replace a song's phrases/syllables. phrases = [{"text":..., "chars":[{...}]}, ...]."""
    conn.execute("DELETE FROM phrases WHERE song_id = ?", (sid,))
    for pi, ph in enumerate(phrases):
        cur = conn.execute("INSERT INTO phrases (song_id, idx, text) VALUES (?,?,?)",
                           (sid, pi, ph["text"]))
        conn.executemany(
            "INSERT INTO syllables (phrase_id, idx, char, jyutping, tone, tone_class, start_s, end_s, midi) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            [(cur.lastrowid, ci, c["c"], c["jp"], c["tone"], c["cls"], c["start"], c["end"], c["midi"])
             for ci, c in enumerate(ph["chars"])])
    blob = array("f", pitch).tobytes() if pitch is not None else None
    conn.execute("""INSERT INTO alignments (song_id, match_ratio, pitched_ratio, whisper_model, asr_json, pitch_f32)
                    VALUES (?,?,?,?,?,?)
                    ON CONFLICT(song_id) DO UPDATE SET
                      match_ratio = excluded.match_ratio, pitched_ratio = excluded.pitched_ratio,
                      whisper_model = COALESCE(excluded.whisper_model, alignments.whisper_model),
                      asr_json = COALESCE(excluded.asr_json, alignments.asr_json),
                      pitch_f32 = COALESCE(excluded.pitch_f32, alignments.pitch_f32),
                      processed_at = datetime('now')""",
                 (sid, match_ratio, pitched_ratio, whisper_model,
                  json.dumps(asr, ensure_ascii=False) if asr is not None else None, blob))


def load_pitch(conn, sid):
    row = conn.execute("SELECT pitch_f32 FROM alignments WHERE song_id = ?", (sid,)).fetchone()
    if not row or row["pitch_f32"] is None:
        return None
    a = array("f")
    a.frombytes(row["pitch_f32"])
    return a


def load_asr(conn, sid):
    row = conn.execute("SELECT asr_json FROM alignments WHERE song_id = ?", (sid,)).fetchone()
    return json.loads(row["asr_json"]) if row and row["asr_json"] else None


def song_phrases(conn, sid):
    """[(text, [syllable rows...]), ...] in sung order."""
    out = []
    for ph in conn.execute("SELECT id, text FROM phrases WHERE song_id = ? ORDER BY idx", (sid,)):
        syl = conn.execute("SELECT * FROM syllables WHERE phrase_id = ? ORDER BY idx",
                           (ph["id"],)).fetchall()
        out.append((ph["text"], syl))
    return out


def training_songs(conn, min_match=0.5):
    """Songs usable for training: aligned, not excluded, good enough match."""
    return conn.execute("""SELECT s.id, s.slug, a.match_ratio FROM songs s
                           JOIN alignments a ON a.song_id = s.id
                           WHERE s.excluded = 0 AND a.match_ratio >= ?
                           ORDER BY s.slug""", (min_match,)).fetchall()


# --- training runs ---------------------------------------------------------
def start_run(conn, base_model, params, splits, output_dir, n_phrases) -> int:
    cur = conn.execute("""INSERT INTO training_runs (base_model, params_json, output_dir, n_songs, n_phrases)
                          VALUES (?,?,?,?,?)""",
                       (base_model, json.dumps(params), str(output_dir), len(splits), n_phrases))
    conn.executemany("INSERT INTO training_run_songs (run_id, song_id, split) VALUES (?,?,?)",
                     [(cur.lastrowid, sid, split) for sid, split in splits.items()])
    conn.commit()
    return cur.lastrowid


def save_samples(conn, run_id, samples):
    """samples: [(prompt, real, raw, steered, song_id), ...]"""
    conn.execute("DELETE FROM training_samples WHERE run_id = ?", (run_id,))
    conn.executemany(
        "INSERT INTO training_samples (run_id, idx, song_id, prompt, real, raw, steered) "
        "VALUES (?,?,?,?,?,?,?)",
        [(run_id, i, sid, prompt, real, raw, steered)
         for i, (prompt, real, raw, steered, sid) in enumerate(samples)])


def finish_run(conn, run_id, status, metrics=None, notes=None):
    conn.execute("""UPDATE training_runs SET status = ?, metrics_json = ?, notes = ?,
                    finished_at = datetime('now') WHERE id = ?""",
                 (status, json.dumps(metrics) if metrics else None, notes, run_id))
    conn.commit()
