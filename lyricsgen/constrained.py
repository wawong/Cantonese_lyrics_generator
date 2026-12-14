"""Constrained generation: exactly one Chinese character per note.

At each of the N notes the model may only pick a token that decodes to
exactly one Chinese character. After the N-th character it may only end the
line. The output therefore always has exactly one character per note.

Optionally the tones are steered too: from the second note on, each candidate
character's score is adjusted by how its 0243 tone moves relative to the
previous character, compared with the melody's step between the two notes:
against the melody -> strong penalty, with it -> small bonus, oblique -> 0.
Unknown tones get a small penalty. Across a rest nothing is steered.

The pure-Python parts (which tokens are single characters, what is allowed at
each step, the steering rule) need no torch, so they can be tested anywhere.
"""
import math
import re

CJK_CHAR = re.compile(r"[㐀-䶿一-鿿豈-﫿]")


def single_char_token_ids(tok) -> list[int]:
    """Token ids that decode to exactly one Chinese character.

    Takes a few seconds for a ~150k-token vocabulary; call it once per tokenizer.
    """
    ids = []
    for i in range(len(tok)):
        s = tok.decode([i])
        if len(s) == 1 and CJK_CHAR.fullmatch(s):
            ids.append(i)
    return ids


def stop_token_ids(tok) -> list[int]:
    """Tokens that may end the line: newline (if it is a single token) and end-of-text."""
    ids = set()
    nl = tok.encode("\n", add_special_tokens=False)
    if len(nl) == 1:
        ids.add(nl[0])
    if tok.eos_token_id is not None:
        ids.add(tok.eos_token_id)
    return sorted(ids)


def allowed_at(step: int, n_notes: int, char_ids, stop_ids):
    """Which tokens may be generated at this step (0-based)."""
    return char_ids if step < n_notes else stop_ids


# --- tone steering -------------------------------------------------------------
OPPOSE, FOLLOW, UNKNOWN = 4.0, 0.5, 1.0     # default score adjustments


def token_tone_classes(tok, char_ids) -> dict:
    """{token id: 0243 level or None} for single-character tokens (~1 ms each)."""
    from .cantonese import jyutping_of, tone_class

    return {i: tone_class(jyutping_of(tok.decode([i]))[0]) for i in char_ids}


def melody_signs(midis, starts=None, ends=None):
    """Per note: the melody's direction from the previous note (-1/0/+1), or None
    for the first note, after a rest, or where a pitch is unknown."""
    from .metrics import REST, SAME, _ok, _sign

    out = [None] * len(midis)
    for t in range(1, len(midis)):
        if not (_ok(midis[t]) and _ok(midis[t - 1])):
            continue
        if starts is not None and ends is not None and _ok(starts[t]) and _ok(ends[t - 1]) \
                and starts[t] - ends[t - 1] >= REST:
            continue
        out[t] = _sign(midis[t] - midis[t - 1], SAME)
    return out


def steer_delta(prev_cls, cand_cls, msign, weight=1.0):
    """Score adjustment for one candidate (the rule the torch version applies)."""
    if cand_cls is None:
        return -UNKNOWN * weight
    if prev_cls is None or msign is None:
        return 0.0
    d = cand_cls - prev_cls
    sc = 0 if d == 0 else (1 if d > 0 else -1)
    if sc * msign == -1:
        return -OPPOSE * weight
    if sc == msign:
        return FOLLOW * weight
    return 0.0


def make_processor(prompt_len: int, n_notes: int, char_ids, stop_ids,
                   classes=None, msigns=None, weight=1.0):
    """A transformers LogitsProcessor enforcing allowed_at(), and steering tones
    when `classes` ({token id: 0243 level}) and `msigns` (melody_signs) are given."""
    import torch
    from transformers import LogitsProcessor

    steer = classes is not None and msigns is not None and weight > 0

    class OneCharPerNote(LogitsProcessor):
        def __init__(self):
            self.t = None

        def _build(self, size, device):
            char = torch.zeros(size, dtype=torch.bool, device=device)
            char[[i for i in char_ids if i < size]] = True
            stop = torch.zeros(size, dtype=torch.bool, device=device)
            stop[[i for i in stop_ids if i < size]] = True
            cls = torch.full((size,), float("nan"), device=device)
            if steer:
                ids = [i for i, c in classes.items() if c is not None and i < size]
                cls[ids] = torch.tensor([float(classes[i]) for i in ids], device=device)
            self.t = {"char": char, "stop": stop, "cls": cls}

        def __call__(self, input_ids, scores):
            if self.t is None:
                self._build(scores.shape[-1], scores.device)
            step = input_ids.shape[1] - prompt_len
            if step >= n_notes:
                return scores.masked_fill(~self.t["stop"], -math.inf)
            if steer:
                cls = self.t["cls"]
                scores = scores - UNKNOWN * weight * (torch.isnan(cls) & self.t["char"]).to(scores.dtype)
                ms = msigns[step] if step < len(msigns) else None
                prev = cls[input_ids[0, -1]] if step > 0 else torch.tensor(float("nan"))
                if ms is not None and not torch.isnan(prev):
                    sc = torch.sign(cls - prev)                     # nan for unknown tones
                    delta = torch.zeros_like(cls)
                    delta[sc * ms == -1] = -OPPOSE * weight          # against the melody
                    delta[sc == ms] = FOLLOW * weight                # with the melody
                    scores = scores + delta.to(scores.dtype).unsqueeze(0)
            return scores.masked_fill(~self.t["char"], -math.inf)

    return OneCharPerNote()


def generate_line(model, tok, prompt: str, n_notes: int, char_ids, stop_ids, device,
                  classes=None, msigns=None, weight=1.0,
                  do_sample=False, temperature=0.8, top_p=0.9) -> str:
    """Generate exactly n_notes Chinese characters for the melody in `prompt`.

    With classes + msigns, tones are steered to follow the melody (see module doc).
    """
    import torch
    from transformers import LogitsProcessorList

    enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(device)
    plen = enc["input_ids"].shape[1]
    kwargs = dict(do_sample=do_sample, temperature=temperature, top_p=top_p) if do_sample \
        else dict(do_sample=False)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=n_notes + 1, pad_token_id=tok.pad_token_id,
                             logits_processor=LogitsProcessorList(
                                 [make_processor(plen, n_notes, char_ids, stop_ids,
                                                 classes, msigns, weight)]),
                             **kwargs)
    text = tok.decode(out[0, plen:plen + n_notes], skip_special_tokens=True)
    return "".join(CJK_CHAR.findall(text))
