#!/usr/bin/env python3
"""Retrain the melody -> lyrics model from everything in the database.

    python train.py                     # train on all usable songs
    python train.py --dry-run           # just show the dataset (no GPU needed)
    python train.py --db D:/lyrics.db --epochs 5 --notes "added 50 songs"

Each run:
  1. reads all aligned, non-excluded songs with match >= --min-match from the database;
  2. holds out ~10% of songs (by song, not by phrase) for validation;
  3. fine-tunes a LoRA adapter on --base-model (fits a 16 GB GPU);
  4. generates lyrics for held-out melodies and scores them:
       length_match        generated phrase has one character per note (forced, so 1.0)
       tone_fit            share of neighbouring notes where the generated lyrics'
                           0243 tones don't move against the melody (pairs across a
                           rest don't count), the standard measure; generated with
                           tone steering (--tone-weight)
       tone_fit_raw        the same without steering: what the model learned itself
       tone_fit_ref        the same for the real lyrics, i.e. the target to reach
       tone_agreement(_ref) stricter: tones move exactly with the melody;
  5. records everything in the training_runs table (see: python songdb.py runs).
The adapter is saved to models/run_<timestamp>/ along with samples.txt and run.json.
The generated sample lines are also stored in the database; see them with
    python songdb.py show-run <run number>
"""
from lyricsgen.bootstrap import use_venv

use_venv()  # re-run with .venv's Python if started with another one

import argparse
import importlib.util
import json
import math
import os
import random
import sys
import time
from pathlib import Path

# Triton (torch.compile's GPU compiler) doesn't exist on Windows. Without it,
# anything that tries torch.compile crashes, so turn compiling off; training
# doesn't need it.
if importlib.util.find_spec("triton") is None:
    os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

from lyricsgen import db
from lyricsgen.dataset import build

ROOT = Path(__file__).resolve().parent
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", help="database file (default: $LYRICS_DB or data/lyrics.db)")
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-3B")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=256, help="max tokens per example")
    ap.add_argument("--min-match", type=float, default=0.5, help="skip songs aligned worse than this")
    ap.add_argument("--val-fraction", type=float, default=0.1)
    ap.add_argument("--eval-samples", type=int, default=40)
    ap.add_argument("--tone-weight", type=float, default=1.0,
                    help="strength of tone steering when generating (0 = off)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", help="output folder (default models/run_<timestamp>)")
    ap.add_argument("--notes", help="free text stored with the run")
    ap.add_argument("--dry-run", action="store_true", help="show the dataset and exit")
    return ap.parse_args()


def set_training(model, flag):
    """model.train()/model.eval() without their hooks.

    Recent transformers versions hook train() to load optional Triton speed-up
    code, which crashes on Windows ("No module named 'triton'"). Dropout and the
    rest only read the .training flag, so set it directly.
    """
    for m in model.modules():
        m.training = flag


# --- training ----------------------------------------------------------------
def encode(tok, ex, max_len):
    p = tok(ex["prompt"], add_special_tokens=False)["input_ids"]
    t = tok(ex["target"] + "\n", add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    return {"input_ids": (p + t)[:max_len], "labels": ([-100] * len(p) + t)[:max_len]}


def collate(items, pad_id, device):
    import torch

    n = max(len(x["input_ids"]) for x in items)
    ids = torch.full((len(items), n), pad_id, dtype=torch.long)
    labels = torch.full((len(items), n), -100, dtype=torch.long)
    mask = torch.zeros((len(items), n), dtype=torch.long)
    for i, x in enumerate(items):
        k = len(x["input_ids"])
        ids[i, :k] = torch.tensor(x["input_ids"])
        labels[i, :k] = torch.tensor(x["labels"])
        mask[i, :k] = 1
    return {"input_ids": ids.to(device), "labels": labels.to(device), "attention_mask": mask.to(device)}


def batches(data, size):
    for i in range(0, len(data), size):
        yield data[i:i + size]


def mean_loss(model, data, tok, bs, device):
    import torch

    if not data:
        return None
    set_training(model, False)
    total, n = 0.0, 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for b in batches(data, bs):
            total += model(**collate(b, tok.pad_token_id, device)).loss.item() * len(b)
            n += len(b)
    set_training(model, True)
    return total / n


def evaluate(model, tok, examples, device, tone_weight=1.0):
    """Generate lyrics for each melody and score them against the melody.

    Each melody is generated twice, always with exactly one Chinese character
    per note (lyricsgen/constrained.py):
      raw      the model alone              -> tone_fit_raw
      steered  tones steered to the melody  -> tone_fit (the main score)
    """
    from lyricsgen.cantonese import jyutping_of, tone_class
    from lyricsgen.constrained import (generate_line, melody_signs, single_char_token_ids,
                                       stop_token_ids, token_tone_classes)
    from lyricsgen.metrics import agreement, non_opposing, tone_pairs

    char_ids, stop_ids = single_char_token_ids(tok), stop_token_ids(tok)
    print(f"  {len(char_ids)} single-character tokens allowed; looking up their tones ...", flush=True)
    classes = token_tone_classes(tok, char_ids)
    print(f"  {sum(c is not None for c in classes.values())} with a known tone", flush=True)
    set_training(model, False)
    raw_pairs, gen_pairs, ref_pairs, len_ok, samples = [], [], [], 0, []

    def tones(text):
        return [tone_class(j) for j in jyutping_of(text)] if text else []

    for ex in examples:
        n = len(ex["midis"])
        timing = (ex.get("starts"), ex.get("ends"))
        raw = generate_line(model, tok, ex["prompt"], n, char_ids, stop_ids, device)
        steered = generate_line(model, tok, ex["prompt"], n, char_ids, stop_ids, device,
                                classes, melody_signs(ex["midis"], *timing), tone_weight)
        len_ok += len(steered) == n
        raw_pairs += tone_pairs(ex["midis"], tones(raw), *timing)
        gen_pairs += tone_pairs(ex["midis"], tones(steered), *timing)
        ref_pairs += tone_pairs(ex["midis"], tones(ex["target"]), *timing)
        samples.append((ex["prompt"], ex["target"], raw, steered, ex["song_id"]))
    set_training(model, True)
    return {
        "length_match": len_ok / max(1, len(examples)),
        "tone_fit": non_opposing(gen_pairs),
        "tone_fit_raw": non_opposing(raw_pairs),
        "tone_fit_ref": non_opposing(ref_pairs),
        "tone_agreement": agreement(gen_pairs),
        "tone_agreement_ref": agreement(ref_pairs),
    }, samples


def train_and_eval(args, train, val, out_dir):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    if not torch.cuda.is_available():
        sys.exit("No CUDA GPU available; run check_gpu.py.")
    device = "cuda"
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    tok = AutoTokenizer.from_pretrained(args.base_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=torch.bfloat16)
    model = model.to(device=device, dtype=torch.bfloat16)
    model = get_peft_model(model, LoraConfig(
        r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05,
        target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    train_enc = [encode(tok, ex, args.max_len) for ex in train]
    val_enc = [encode(tok, ex, args.max_len) for ex in val]
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    steps_per_epoch = math.ceil(len(train_enc) / args.batch_size / args.grad_accum)
    total = steps_per_epoch * args.epochs
    sched = get_cosine_schedule_with_warmup(opt, max(1, total // 20), total)

    set_training(model, True)
    history = []
    for epoch in range(1, args.epochs + 1):
        random.shuffle(train_enc)
        t0, running, nb = time.time(), 0.0, 0
        all_b = list(batches(train_enc, args.batch_size))
        for bi, b in enumerate(all_b, 1):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**collate(b, tok.pad_token_id, device)).loss
            (loss / args.grad_accum).backward()
            running, nb = running + loss.item(), nb + 1
            if bi % args.grad_accum == 0 or bi == len(all_b):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
        val_loss = mean_loss(model, val_enc, tok, args.batch_size, device)
        history.append({"epoch": epoch, "train_loss": running / nb, "val_loss": val_loss})
        print(f"epoch {epoch}/{args.epochs}: train loss {running / nb:.3f}"
              + (f", val loss {val_loss:.3f}" if val_loss is not None else "")
              + f" ({time.time() - t0:.0f}s)")

    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)

    pool = val if val else train
    eval_set = random.Random(args.seed).sample(pool, min(args.eval_samples, len(pool)))
    print(f"Generating lyrics for {len(eval_set)} {'held-out' if val else 'TRAINING'} melodies ...")
    scores, samples = evaluate(model, tok, eval_set, device, args.tone_weight)

    with open(out_dir / "samples.txt", "w", encoding="utf-8") as f:
        for prompt, ref, raw, steered, _ in samples:
            f.write(f"{prompt}\n  real   : {ref}\n  raw    : {raw}\n  steered: {steered}\n\n")
    metrics = {**scores,
               "train_loss": history[-1]["train_loss"],
               "val_loss": history[-1]["val_loss"],
               "eval_on": "val" if val else "train (no held-out songs yet)"}
    (out_dir / "run.json").write_text(json.dumps(
        {"params": {k: v for k, v in vars(args).items() if k != "db"},
         "history": history, "metrics": metrics}, ensure_ascii=False, indent=1), encoding="utf-8")
    return metrics, samples


def main():
    sys.stdout.reconfigure(errors="replace")
    args = parse_args()
    conn = db.connect(args.db)
    train, val, splits = build(conn, args.min_match, args.val_fraction)
    n_val_songs = sum(s == "val" for s in splits.values())
    print(f"Database: {db.resolve(args.db)}")
    print(f"Dataset: {len(splits)} song(s) ({n_val_songs} held out), "
          f"{len(train)} training phrases, {len(val)} validation phrases.")

    if args.dry_run:
        for ex in (train + val)[:3]:
            print("-" * 40 + f"\n{ex['prompt']}{ex['target']}")
        return
    if not train:
        sys.exit("No training phrases. Run prepare_data.py and check tone_stats.py first.")
    if len(splits) < 10:
        print(f"[WARN] Only {len(splits)} song(s): this run only tests the pipeline. "
              "The model needs 100+ songs to learn anything useful.")

    out_dir = Path(args.out) if args.out else ROOT / "models" / time.strftime("run_%Y%m%d_%H%M%S")
    params = {k: v for k, v in vars(args).items() if k not in ("db", "dry_run", "notes")}
    run_id = db.start_run(conn, args.base_model, params, splits, out_dir, len(train) + len(val))
    print(f"Training run #{run_id} -> {out_dir}")
    try:
        metrics, samples = train_and_eval(args, train, val, out_dir)
    except BaseException as e:  # record crashes and Ctrl+C too
        import traceback

        tb = traceback.extract_tb(e.__traceback__)
        ours = [f for f in tb if Path(f.filename).resolve().parent == ROOT]
        where = "; ".join(f"{Path(f.filename).name}:{f.lineno}" for f in ours[-2:])
        lib = f"{Path(tb[-1].filename).parent.name}/{Path(tb[-1].filename).name}:{tb[-1].lineno}" if tb else ""
        db.finish_run(conn, run_id, "failed",
                      notes=f"{type(e).__name__}: {e} [at {where}; in {lib}]"[:500])
        raise
    db.save_samples(conn, run_id, samples)   # travels with the database (share_db.py)
    db.finish_run(conn, run_id, "done", metrics, args.notes)
    print("\nResults:")
    for k, v in metrics.items():
        print(f"  {k:20s} {v:.3f}" if isinstance(v, float) else f"  {k:20s} {v}")
    print(f"Samples: {out_dir / 'samples.txt'}")


if __name__ == "__main__":
    main()
