#!/usr/bin/env python3
"""Upload the encrypted database to tmpfiles.org, so another PC can fetch it.

No account and no login. The file is encrypted, so only someone with the
password can read it, and the link expires after 60 minutes.

    python share_db.py                 (uploads lyrics.db.enc)

It prints a short code. On the other PC:
    python fetch_db.py <code>
"""
from lyricsgen.bootstrap import use_venv

use_venv()  # re-run with .venv's Python if started with another one

import argparse
import sys

from lyricsgen import db, tmpfiles, vault


def spell(ch):
    """'l' -> 'l(small L)', 'I' -> 'I(CAPITAL i)', '1' -> '1(digit)' ..."""
    if ch.isdigit():
        return f"{ch}(digit)"
    if ch.isupper():
        return f"{ch}(CAPITAL {ch.lower()})" if ch in "IO" else f"{ch}(CAPITAL)"
    return f"{ch}(small {ch.upper()})" if ch in "lo" else f"{ch}(small)"


def main():
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", help="database file (default: $LYRICS_DB or lyrics.db.enc)")
    args = ap.parse_args()

    path = db.resolve(args.db)
    if not path.exists():
        sys.exit(f"{path} does not exist.")
    with open(path, "rb") as f:
        if f.read(len(vault.MAGIC)) != vault.MAGIC:
            sys.exit(f"{path.name} is not an encrypted database; refusing to upload it.")
    size = path.stat().st_size
    print(f"Uploading {path.name} ({size / 1024:.0f} KB, encrypted) to tmpfiles.org ...", flush=True)
    try:
        code = tmpfiles.upload(path)
    except Exception as e:  # noqa: BLE001
        sys.exit(f"Upload failed: {e}")
    print()
    print("=" * 40)
    print(f"   CODE:   {code}")
    print("=" * 40)
    print("Spelled out (upper/lower case matters):")
    print("   " + "  ".join(spell(ch) for ch in code))
    print("Expires in 60 minutes. On the other PC run:")
    print(f"   python fetch_db.py {code}")


if __name__ == "__main__":
    main()
