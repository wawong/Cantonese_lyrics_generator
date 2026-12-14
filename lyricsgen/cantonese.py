"""Lyrics cleaning, Jyutping lookup and the 0243 tone-level system."""
import re
from pathlib import Path

CJK = re.compile(r"[㐀-䶿一-鿿豈-﫿]")
# Credit lines such as "作詞：xxx" / "曲: xxx" that often come with lyrics copied from the web.
META = re.compile(r"(作詞|作曲|編曲|監製|填詞|主唱|演唱|歌手|詞|曲)\s*[:：]")
SYLLABLE = re.compile(r"[a-z]+[1-6]")

# 0243: the four melodic pitch levels Cantonese lyricists use. Entering tones
# (-p/-t/-k endings) are written as 1/3/6 in Jyutping, so they map correctly.
TONE_TO_0243 = {1: 4, 2: 3, 3: 3, 5: 2, 6: 2, 4: 0}


def read_text(path: Path) -> str:
    """Read a lyrics file, tolerating the encodings Windows users commonly save in."""
    raw = Path(path).read_bytes()
    for enc in ("utf-8-sig", "big5hkscs", "gb18030", "utf-16"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def clean_lyrics(text: str) -> list[str]:
    """Return lyric lines containing only Chinese characters.

    Drops credit lines, and drops English words, punctuation and tags such as [Chorus].
    """
    lines = []
    for line in text.splitlines():
        if META.search(line):
            continue
        chars = "".join(CJK.findall(line))
        if chars:
            lines.append(chars)
    return lines


def jyutping_of(text: str) -> list[str | None]:
    """One Jyutping syllable (e.g. 'oi3') per character, or None if unknown."""
    import pycantonese

    out: list[str | None] = []
    for word, jp in pycantonese.characters_to_jyutping(text):
        syls = SYLLABLE.findall(jp) if jp else []
        if len(syls) == len(word):
            out.extend(syls)
            continue
        # Segmentation mismatch: fall back to looking up characters one at a time.
        for ch in word:
            r = pycantonese.characters_to_jyutping(ch)
            s = SYLLABLE.findall(r[0][1]) if r and r[0][1] else []
            out.append(s[0] if s else None)
    return out


def tone(jp: str | None) -> int | None:
    return int(jp[-1]) if jp else None


def tone_class(jp: str | None) -> int | None:
    t = tone(jp)
    return TONE_TO_0243.get(t) if t else None
