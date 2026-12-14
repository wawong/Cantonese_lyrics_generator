"""Constrained generation: exactly one Chinese character per note.

At each of the N notes the model may only pick a token that decodes to
exactly one Chinese character. After the N-th character it may only end the
line. The output therefore always has exactly one character per note.

The pure-Python parts (which tokens are single characters, what is allowed at
each step) need no torch, so they can be tested anywhere.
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


def make_processor(prompt_len: int, n_notes: int, char_ids, stop_ids):
    """A transformers LogitsProcessor enforcing allowed_at()."""
    import torch
    from transformers import LogitsProcessor

    class OneCharPerNote(LogitsProcessor):
        def __init__(self):
            self.masks = None

        def _build(self, size, device):
            char = torch.zeros(size, dtype=torch.bool, device=device)
            char[[i for i in char_ids if i < size]] = True
            stop = torch.zeros(size, dtype=torch.bool, device=device)
            stop[[i for i in stop_ids if i < size]] = True
            self.masks = {"char": char, "stop": stop}

        def __call__(self, input_ids, scores):
            if self.masks is None:
                self._build(scores.shape[-1], scores.device)
            step = input_ids.shape[1] - prompt_len
            mask = self.masks["char" if step < n_notes else "stop"]
            return scores.masked_fill(~mask, -math.inf)

    return OneCharPerNote()


def generate_line(model, tok, prompt: str, n_notes: int, char_ids, stop_ids, device,
                  do_sample=False, temperature=0.8, top_p=0.9) -> str:
    """Generate exactly n_notes Chinese characters for the melody in `prompt`."""
    import torch
    from transformers import LogitsProcessorList

    enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(device)
    plen = enc["input_ids"].shape[1]
    kwargs = dict(do_sample=do_sample, temperature=temperature, top_p=top_p) if do_sample \
        else dict(do_sample=False)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=n_notes + 1, pad_token_id=tok.pad_token_id,
                             logits_processor=LogitsProcessorList(
                                 [make_processor(plen, n_notes, char_ids, stop_ids)]),
                             **kwargs)
    text = tok.decode(out[0, plen:plen + n_notes], skip_special_tokens=True)
    return "".join(CJK_CHAR.findall(text))
