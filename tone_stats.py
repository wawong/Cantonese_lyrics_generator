#!/usr/bin/env python3
"""Check how well the sung melody follows the word tones (0243) in processed data.

For each pair of neighbouring characters in a line, it compares
  - the melody step: whether the second note is higher, lower or the same;
  - the tone step: whether the second character's 0243 level is higher, lower or the same.

Real Cantopop should agree far above the shuffled baseline. If it doesn't,
the timing or pitch for that song is probably wrong.

    python tone_stats.py [--min-match 0.5]
"""
import argparse
import json
import random
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent / "data/processed"
SAME = 0.75  # notes within this many semitones count as "same pitch"


def sign(x, eps=0.0):
    return 0 if abs(x) <= eps else (1 if x > 0 else -1)


def pairs(song):
    for line in song["lines"]:
        cs = line["chars"]
        for a, b in zip(cs, cs[1:]):
            if None not in (a["midi"], b["midi"], a["cls"], b["cls"]):
                yield b["midi"] - a["midi"], b["cls"] - a["cls"]


def agreement(ps):
    ps = list(ps)
    if not ps:
        return None, 0
    hit = sum(sign(dm, SAME) == sign(dc) for dm, dc in ps)
    return hit / len(ps), len(ps)


def main():
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-match", type=float, default=0.5)
    args = ap.parse_args()

    files = sorted(OUT.glob("*.json"))
    if not files:
        print(f"No processed songs in {OUT}. Run prepare_data.py first.")
        return
    all_pairs, rnd_pairs = [], []
    rng = random.Random(0)
    print(f"{'song':40s} match  pairs  agree")
    for f in files:
        song = json.loads(f.read_text(encoding="utf-8"))
        ps = list(pairs(song))
        acc, n = agreement(ps)
        skip = song["match_ratio"] < args.min_match
        print(f"{song['song'][:40]:40s} {song['match_ratio']:5.0%} {n:6d}  "
              + (f"{acc:5.0%}" if acc is not None else "  n/a")
              + ("  (excluded: low match)" if skip else ""))
        if skip:
            continue
        all_pairs += ps
        dcs = [dc for _, dc in ps]
        rng.shuffle(dcs)
        rnd_pairs += [(dm, dc) for (dm, _), dc in zip(ps, dcs)]

    acc, n = agreement(all_pairs)
    base, _ = agreement(rnd_pairs)
    if acc is None:
        print("\nNo usable pairs.")
        return
    print(f"\nOverall: {acc:.1%} agreement over {n} note pairs "
          f"(shuffled-tone baseline {base:.1%}).")
    print("A large gap over the baseline means the timing and pitch are working.")


if __name__ == "__main__":
    main()
