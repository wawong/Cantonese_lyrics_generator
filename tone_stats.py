#!/usr/bin/env python3
"""Check how well the sung melody follows the word tones (0243) in the database.

For each pair of neighbouring notes within a musical phrase (pairs across a
rest don't count), it compares the melody step (up/down/level) with the step
between the two characters' 0243 tone levels:

  fit    share of pairs where melody and tones do NOT move in opposite
         directions; the standard measure, and what lyricists follow
  agree  stricter: melody and tones move exactly the same way

Both are shown next to a baseline with the tones shuffled. Real Cantopop
should sit clearly above the baseline; if a song doesn't, its timing or
pitch is probably wrong.

    python tone_stats.py [--db PATH] [--min-match 0.5]
"""
from lyricsgen.bootstrap import use_venv

use_venv()  # re-run with .venv's Python if started with another one

import argparse
import random
import sys

from lyricsgen import db
from lyricsgen.metrics import agreement, non_opposing, tone_pairs


def song_pairs(conn, sid, shuffle_rng=None):
    pairs = []
    for _, syl in db.song_phrases(conn, sid):
        cls = [s["tone_class"] for s in syl]
        if shuffle_rng:
            shuffle_rng.shuffle(cls)
        pairs += tone_pairs([s["midi"] for s in syl], cls,
                            [s["start_s"] for s in syl], [s["end_s"] for s in syl])
    return pairs


def pct(x):
    return f"{x:5.0%}" if x is not None else "  n/a"


def main():
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", help="database file (default: $LYRICS_DB or lyrics.db.enc)")
    ap.add_argument("--min-match", type=float, default=0.5)
    args = ap.parse_args()

    conn = db.connect(args.db)
    rows = conn.execute("""SELECT s.id, s.slug, s.excluded, a.match_ratio FROM songs s
                           JOIN alignments a ON a.song_id = s.id ORDER BY s.slug""").fetchall()
    if not rows:
        print("No aligned songs in the database. Run prepare_data.py first.")
        return

    all_pairs, rnd_pairs = [], []
    print(f"{'song':28s} match  pairs   fit (base)  agree (base)")
    for r in rows:
        ps = song_pairs(conn, r["id"])
        rp = song_pairs(conn, r["id"], random.Random(r["id"]))
        skip = r["match_ratio"] < args.min_match or r["excluded"]
        why = "  (excluded)" if r["excluded"] else "  (excluded: low match)" if skip else ""
        print(f"{r['slug'][:28]:28s} {r['match_ratio']:5.0%} {len(ps):6d}  {pct(non_opposing(ps))} "
              f"({pct(non_opposing(rp))})  {pct(agreement(ps))} ({pct(agreement(rp))}){why}")
        if not skip:
            all_pairs += ps
            rnd_pairs += rp

    if not all_pairs:
        print("\nNo usable pairs.")
        return
    print(f"\nOverall over {len(all_pairs)} note pairs:")
    print(f"  fit    {non_opposing(all_pairs):.1%}   (shuffled tones {non_opposing(rnd_pairs):.1%})")
    print(f"  agree  {agreement(all_pairs):.1%}   (shuffled tones {agreement(rnd_pairs):.1%})")
    print("Clearly above the shuffled baseline = timing and pitch are working.")


if __name__ == "__main__":
    main()
