#!/usr/bin/env python3
"""Browse and edit the song database.

    python songdb.py list
    python songdb.py show king_of_karaoke
    python songdb.py set king_of_karaoke singer=陳奕迅 album="Shall We Dance? Shall We Talk!" year=2000
    python songdb.py set king_of_karaoke excluded=1          # leave out of training
    python songdb.py people [--role lyricist]
    python songdb.py person 林夕                              # every song credited to someone
    python songdb.py runs                                     # training history
    python songdb.py show-run 7                               # a run's generated lines vs the real ones
    python songdb.py forget-password                          # do this before leaving a shared PC
    python songdb.py change-password
    python songdb.py import-plain data/lyrics.db              # move an unencrypted db into lyrics.db.enc

Several names for one role are separated by / or 、  e.g. composer=甲/乙
Add --db PATH (or set LYRICS_DB) to use a database outside the default data/lyrics.db.
"""
from lyricsgen.bootstrap import use_venv

use_venv()  # re-run with .venv's Python if started with another one

import argparse
import json
import sys

from lyricsgen import db


def fmt_credits(c):
    return "; ".join(f"{r}: {'/'.join(n)}" for r, n in c.items() if n) or "-"


def cmd_list(conn, args):
    rows = conn.execute("""
        SELECT s.id, s.slug, s.title, s.year, s.excluded, a.match_ratio,
               (SELECT COUNT(*) FROM phrases p WHERE p.song_id = s.id) AS n_phrases,
               (SELECT group_concat(p.name, '/') FROM credits c JOIN people p ON p.id = c.person_id
                 WHERE c.song_id = s.id AND c.role = 'singer') AS singers
        FROM songs s LEFT JOIN alignments a ON a.song_id = s.id ORDER BY s.slug""").fetchall()
    if not rows:
        print("Database is empty.")
        return
    print(f"{'slug':24s} {'title':14s} {'singer':12s} {'year':>4s} {'match':>5s} {'phr':>4s}")
    for r in rows:
        match = f"{r['match_ratio']:.0%}" if r["match_ratio"] is not None else "-"
        print(f"{r['slug'][:24]:24s} {(r['title'] or '')[:14]:14s} {(r['singers'] or '-')[:12]:12s} "
              f"{r['year'] or '':>4} {match:>5s} {r['n_phrases']:4d}"
              + ("  [excluded]" if r["excluded"] else ""))
    print(f"\n{len(rows)} song(s)")


def cmd_show(conn, args):
    s = conn.execute("SELECT * FROM songs WHERE slug = ?", (args.slug,)).fetchone()
    if not s:
        sys.exit(f"No song '{args.slug}'.")
    a = conn.execute("SELECT match_ratio, pitched_ratio, whisper_model, processed_at "
                     "FROM alignments WHERE song_id = ?", (s["id"],)).fetchone()
    for k in ("slug", "title", "album", "year", "duration_s", "source_file", "source_sha256",
              "audio_file", "audio_ext", "excluded", "notes", "added_at", "updated_at"):
        if s[k] is not None:
            print(f"{k:14s} {s[k]}")
    for role, names in db.credits_of(conn, s["id"]).items():
        if names:
            print(f"{role:14s} {' / '.join(names)}")
    if a:
        print(f"{'match':14s} {a['match_ratio']:.0%}  (pitched {a['pitched_ratio']:.0%}, "
              f"{a['whisper_model'] or '?'}, {a['processed_at']})")
    if args.phrases:
        for text, syl in db.song_phrases(conn, s["id"]):
            notes = " ".join(f"{r['midi']:.0f}" if r["midi"] is not None else "?" for r in syl)
            tones = "".join(str(r["tone_class"]) if r["tone_class"] is not None else "?" for r in syl)
            print(f"  {text}\n    0243 {tones}   midi {notes}")


def cmd_set(conn, args):
    from lyricsgen.cantonese import split_names

    sid = db.song_id(conn, args.slug)
    if sid is None:
        sys.exit(f"No song '{args.slug}'. Run prepare_data.py first so it is registered.")
    fields = {}
    for kv in args.pairs:
        if "=" not in kv:
            sys.exit(f"Expected key=value, got '{kv}'")
        k, v = kv.split("=", 1)
        k = k.strip().lower()
        if k in db.ROLES:
            db.set_credits(conn, sid, k, split_names(v))
        elif k in ("title", "album", "notes"):
            fields[k] = v or None
        elif k in ("year", "excluded"):
            fields[k] = int(v) if v else None
        else:
            sys.exit(f"Unknown key '{k}'. Use: {', '.join(db.ROLES)}, title, album, year, notes, excluded")
    if fields:
        db.upsert_song(conn, args.slug, **fields)
    conn.commit()
    args.phrases = False
    cmd_show(conn, args)


def cmd_people(conn, args):
    q = """SELECT p.name, c.role, COUNT(*) AS n FROM credits c JOIN people p ON p.id = c.person_id
           {where} GROUP BY p.id, c.role ORDER BY n DESC, p.name"""
    rows = conn.execute(q.format(where="WHERE c.role = ?" if args.role else ""),
                        (args.role,) if args.role else ()).fetchall()
    for r in rows:
        print(f"{r['name']:16s} {r['role']:10s} {r['n']:4d} song(s)")


def cmd_person(conn, args):
    rows = conn.execute("""SELECT s.slug, s.title, s.year, group_concat(c.role, ', ') AS roles
                           FROM credits c JOIN people p ON p.id = c.person_id JOIN songs s ON s.id = c.song_id
                           WHERE p.name = ? GROUP BY s.id ORDER BY s.year, s.slug""",
                        (args.name,)).fetchall()
    if not rows:
        sys.exit(f"No songs credited to '{args.name}'.")
    for r in rows:
        print(f"{r['slug']:24s} {(r['title'] or ''):16s} {r['year'] or '':>4}  {r['roles']}")


def cmd_runs(conn, args):
    rows = conn.execute("SELECT * FROM training_runs ORDER BY id").fetchall()
    if not rows:
        print("No training runs yet.")
        return
    for r in rows:
        m = json.loads(r["metrics_json"]) if r["metrics_json"] else {}
        summary = ", ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in m.items())
        print(f"#{r['id']} {r['started_at']} {r['status']:7s} {r['base_model']}  "
              f"songs={r['n_songs']} phrases={r['n_phrases']}\n     {summary or '-'}\n     {r['output_dir']}")
        if r["notes"]:
            print(f"     notes: {r['notes']}")


def melody_steps(prompt):
    """From a training prompt's 走向 line: per note (step in semitones or None, rest before?)."""
    line = next((ln for ln in prompt.splitlines() if ln.startswith("走向：")), "")
    out, rest = [], False
    for tok in line[len("走向："):].split():
        if tok == "|":
            rest = True
            continue
        out.append((int(tok) if tok.lstrip("+-").isdigit() else None, rest))
        rest = False
    return out


def tone_line(text, steps):
    """(0243 levels, marks): 'x' under a character whose tone moves against the melody."""
    try:
        from lyricsgen.cantonese import jyutping_of, tone_class
    except ImportError:
        return "", ""
    try:
        cls = [tone_class(j) for j in jyutping_of(text)] if text else []
    except ImportError:          # pycantonese not installed
        return "", ""
    sign = lambda x: 0 if x == 0 else (1 if x > 0 else -1)
    marks = []
    for i, c in enumerate(cls):
        bad = False
        if 0 < i < len(steps) and steps[i][0] is not None and not steps[i][1] \
                and c is not None and cls[i - 1] is not None:
            bad = sign(steps[i][0]) * sign(c - cls[i - 1]) == -1
        marks.append("x" if bad else " ")
    return "".join("?" if c is None else str(c) for c in cls), "".join(marks)


def cmd_show_run(conn, args):
    r = conn.execute("SELECT * FROM training_runs WHERE id = ?", (args.run,)).fetchone()
    if not r:
        sys.exit(f"No training run #{args.run}.")
    m = json.loads(r["metrics_json"]) if r["metrics_json"] else {}
    print(f"Run #{r['id']}  {r['started_at']}  {r['status']}  {r['base_model']}  "
          f"songs={r['n_songs']} phrases={r['n_phrases']}")
    print("  " + ", ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in m.items()))
    rows = conn.execute("""SELECT t.*, s.slug FROM training_samples t LEFT JOIN songs s ON s.id = t.song_id
                           WHERE run_id = ? ORDER BY idx LIMIT ?""", (args.run, args.limit)).fetchall()
    if not rows:
        print("\nNo sample lines stored for this run (runs before this feature only have samples.txt).")
        return
    print("\n0243 levels under each line; x = tone moves against the melody\n")
    for row in rows:
        steps = melody_steps(row["prompt"] or "")
        walk = " ".join(("| " if rest else "") + ("·" if i == 0 else "?" if st is None
                                                  else f"{st:+d}" if st else "0")
                        for i, (st, rest) in enumerate(steps))
        print(f"[{row['slug'] or '?'}]  melody steps: {walk}")
        for label in ("real", "raw", "steered"):
            text = row[label] or ""
            levels, marks = tone_line(text, steps)
            print(f"  {label:8s}{text}")
            if levels:
                print(f"  {'':8s}{levels}   {marks.rstrip() and 'clashes: ' + marks.replace(' ', '.')}")
        print()


def _need_encrypted(path):
    if not db.is_encrypted(path):
        sys.exit(f"{path} is not an encrypted database (.enc).")


def cmd_forget_password(args):
    from lyricsgen import vault

    path = db.resolve(args.db)
    _need_encrypted(path)
    if not path.exists():
        sys.exit(f"{path} does not exist.")
    salt = vault.parse_header(path.read_bytes())[0]
    print("Forgotten." if vault.forget_key(salt) else "No remembered password on this computer.")


def cmd_change_password(args):
    from lyricsgen import vault

    path = db.resolve(args.db)
    _need_encrypted(path)
    conn = db.connect(path)  # asks for the current password
    salt, key = conn.change_password(vault.ask_new_password())
    print(f"Password changed; {path.name} re-encrypted. Commit it to publish the change.")
    print("Note: older versions in git history still open with the OLD password.")
    vault.maybe_remember(salt, key)


def cmd_import_plain(args):
    import sqlite3
    from lyricsgen import vault

    src = db.resolve(args.source)
    dst = db.resolve(args.db)
    _need_encrypted(dst)
    if not src.exists():
        sys.exit(f"{src} does not exist.")
    if dst.exists():
        sys.exit(f"{dst} already exists; move it away first if you really want to replace it.")
    plain = sqlite3.connect(str(src))
    data = plain.serialize()
    plain.close()
    conn = vault.open_encrypted(dst, initial=data)
    n = conn.execute("SELECT COUNT(*) FROM songs").fetchone()[0]
    print(f"Imported {n} song(s) from {src} into {dst}.")
    print(f"You can now delete the unencrypted {src}.")


def main():
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", help="database file (default: $LYRICS_DB or data/lyrics.db)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    p = sub.add_parser("show")
    p.add_argument("slug")
    p.add_argument("--phrases", action="store_true", help="also print each phrase with its tones and notes")
    p = sub.add_parser("set")
    p.add_argument("slug")
    p.add_argument("pairs", nargs="+", metavar="key=value")
    p = sub.add_parser("people")
    p.add_argument("--role", choices=db.ROLES)
    p = sub.add_parser("person")
    p.add_argument("name")
    sub.add_parser("runs")
    p = sub.add_parser("show-run", help="a training run's scores and generated sample lines")
    p.add_argument("run", type=int)
    p.add_argument("--limit", type=int, default=20)
    sub.add_parser("forget-password", help="remove the remembered password from this computer")
    sub.add_parser("change-password", help="re-encrypt the database with a new password")
    p = sub.add_parser("import-plain", help="copy an unencrypted .db into a new encrypted database")
    p.add_argument("source", help="the unencrypted SQLite file, e.g. data/lyrics.db")
    args = ap.parse_args()

    special = {"forget-password": cmd_forget_password, "change-password": cmd_change_password,
               "import-plain": cmd_import_plain}
    if args.cmd in special:
        return special[args.cmd](args)
    conn = db.connect(args.db)
    {"list": cmd_list, "show": cmd_show, "set": cmd_set, "people": cmd_people,
     "person": cmd_person, "runs": cmd_runs, "show-run": cmd_show_run}[args.cmd](conn, args)


if __name__ == "__main__":
    main()
