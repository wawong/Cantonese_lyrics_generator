#!/usr/bin/env python3
"""Download a database uploaded with share_db.py and make it this repo's database.

    python fetch_db.py w3AyC0JwXDv1
    python fetch_db.py https://tmpfiles.org/w3AyC0JwXDv1/lyrics.db.enc

The download is checked before anything is replaced: it must be an encrypted
lyrics database that opens with your password. The current lyrics.db.enc is
kept as lyrics.db.enc.bak-<time>. Afterwards, commit it:
    git add lyrics.db.enc && git commit -m "Database from GPU PC" && git push
"""
from lyricsgen.bootstrap import use_venv

use_venv()  # re-run with .venv's Python if started with another one

import argparse
import os
import sys
import time

from lyricsgen import db, tmpfiles, vault


def main():
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("code", help="the code share_db.py printed, or the whole link")
    ap.add_argument("--db", help="database to replace (default: $LYRICS_DB or lyrics.db.enc)")
    args = ap.parse_args()

    try:
        code = tmpfiles.parse_code(args.code)
    except ValueError as e:
        sys.exit(str(e))
    target = db.resolve(args.db)
    print(f"Downloading {code} from tmpfiles.org ...", flush=True)
    try:
        data = tmpfiles.download(code, target.name)
    except Exception as e:  # noqa: BLE001
        sys.exit(f"Download failed: {e}")
    if not data.startswith(vault.MAGIC):
        sys.exit("The download is not an encrypted lyrics database; nothing was changed.")

    # Check it opens with the password before touching the real file.
    tmp = target.with_name(target.name + ".download")
    tmp.write_bytes(data)
    try:
        conn = vault.open_encrypted(tmp)
        n_songs = conn.execute("SELECT COUNT(*) FROM songs").fetchone()[0]
        n_runs = conn.execute("SELECT COUNT(*) FROM training_runs").fetchone()[0]
        conn.close()
    except Exception as e:  # noqa: BLE001
        tmp.unlink(missing_ok=True)
        sys.exit(f"The download doesn't open with this password ({e}); nothing was changed.")

    if target.exists():
        if target.read_bytes() == data:
            tmp.unlink()
            print("Identical to the current database; nothing to do.")
            return
        backup = target.with_name(f"{target.name}.bak-{time.strftime('%Y%m%d-%H%M%S')}")
        os.replace(target, backup)
        print(f"Previous database kept as {backup.name}")
    os.replace(tmp, target)
    print(f"Done: {target.name} now has {n_songs} song(s) and {n_runs} training run(s).")
    print("Commit it with:  git add lyrics.db.enc  &&  git commit -m \"Database from GPU PC\"")


if __name__ == "__main__":
    main()
