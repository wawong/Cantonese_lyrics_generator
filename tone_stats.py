#!/usr/bin/env python3
"""Check how well the sung melody follows the word tones (0243) in the database.

For each pair of neighbouring characters in a phrase, it compares
  - the melody step: whether the second note is higher, lower or the same;
  - the tone step: whether the second character's 0243 level is higher, lower or the same.

Real Cantopop should agree far above the shuffled baseline. If it doesn't,
the timing or pitch for that song is probably wrong.

    python tone_stats.py [--db PATH] [--min-match 0.5]
"""
from lyricsgen.bootstrap import use_venv

use_venv()  # re-run with .venv's Python if started with another one

import argparse
import random
import sys

from lyricsgen import db
from lyricsgen.metrics import agreement, tone_pairs


def main():
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", help="database file (default: $LYRICS_DB or data/lyrics.db)")
    ap.add_argument("--min-match", type=float, default=0.5)
    args = ap.parse_args()

    conn = db.connect(args.db)
    rows = conn.execute("""SELECT s.id, s.slug, s.excluded, a.match_ratio FROM songs s
                           JOIN alignments a ON a.song_id = s.id ORDER BY s.slug""").fetchall()
    if not rows:
        print("No aligned songs in the database. Run prepare_data.py first.")
        return

    all_pairs, rnd_pairs, rng = [], [], random.Random(0)
    print(f"{'song':32s} match  pairs  agree")
    for r in rows:
        ps = []
        for _, syl in db.song_phrases(conn, r["id"]):
            ps += tone_pairs([s["midi"] for s in syl], [s["tone_class"] for s in syl])
        acc = agreement(ps)
        skip = r["match_ratio"] < args.min_match or r["excluded"]
        why = "  (excluded)" if r["excluded"] else "  (excluded: low match)" if skip else ""
        print(f"{r['slug'][:32]:32s} {r['match_ratio']:5.0%} {len(ps):6d}  "
              + (f"{acc:5.0%}" if acc is not None else "  n/a") + why)
        if skip:
            continue
        all_pairs += ps
        dcs = [dc for _, dc in ps]
        rng.shuffle(dcs)
        rnd_pairs += [(dm, dc) for (dm, _), dc in zip(ps, dcs)]

    acc, base = agreement(all_pairs), agreement(rnd_pairs)
    if acc is None:
        print("\nNo usable pairs.")
        return
    print(f"\nOverall: {acc:.1%} agreement over {len(all_pairs)} note pairs "
          f"(shuffled-tone baseline {base:.1%}).")
    print("A large gap over the baseline means the timing and pitch are working.")


if __name__ == "__main__":
    main()
