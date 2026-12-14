"""Lyrics cleaning, Jyutping lookup and the 0243 tone-level system."""
import re
from pathlib import Path

CJK = re.compile(r"[㐀-䶿一-鿿豈-﫿]")
# Credit lines such as "作詞：xxx" / "曲: xxx" / "編：xxx" that often come with lyrics copied from the web.
META = re.compile(r"(作詞|作曲|編曲|填詞|監製|製作|主唱|演唱|原唱|歌手|和音|混音|錄音|詞|曲|編|監)\s*[:：]")
SYLLABLE = re.compile(r"[a-z]+[1-6]")

# Repeat notation: a block starts with a mark ("＊誰人又相信…") and is sung again
# where a line holds only the mark, optionally with a word: "Repeat ＊", "重唱＊", "＊".
REPEAT_MARKS = {"＊": "*", "*": "*", "＃": "#", "#": "#", "△": "△", "▲": "▲",
                "☆": "☆", "★": "★", "※": "※"}
REPEAT_WORD = re.compile(r"repeat|重唱|重複|重复|副歌", re.I)
REPEAT_COUNT = re.compile(r"[x×X]\s*(\d)")
HEADER_LINES = 8  # a title + credits header is expected within the first few lines

# Text that lyrics websites (e.g. Genius) mix into copied lyrics.
SECTION_TAG = re.compile(r"[\[【［〔(（][^\]】］〕)）]{0,30}[\]】］〕)）]")   # [主歌一], 【副歌】, (Chorus)
WIDGET_STARTS = {"you might also like", "you may also like", "相關歌曲", "推薦歌曲"}
REPEAT_INSTRUCTION = re.compile(r"repeat|重唱|重複|重复", re.I)   # "(Repeat *)" is not a label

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


def split_header(text: str) -> tuple[list[str], list[str]]:
    """Split stripped lines into (header, body).

    A header is at most 3 lines (title, artist...) followed by a block of credit lines.
    Without credit lines near the top there is no header.
    """
    lines = [ln.strip() for ln in text.splitlines()]  # strip() also removes full-width spaces
    head = [i for i, ln in enumerate(lines) if ln][:HEADER_LINES]
    first = next((k for k, i in enumerate(head) if META.search(lines[i])), None)
    if first is None or first > 3:
        return [], lines
    end = first
    while end + 1 < len(head) and META.search(lines[head[end + 1]]):
        end += 1
    return [ln for ln in lines[:head[end] + 1] if ln], lines[head[end] + 1:]


# Credit labels -> database roles (labels not listed, e.g. 和音, are ignored).
ROLE_LABELS = {
    "singer": ("singer", "主唱", "演唱", "原唱", "歌手"),
    "composer": ("composer", "作曲", "曲"),
    "lyricist": ("lyricist", "作詞", "填詞", "詞"),
    "arranger": ("arranger", "編曲", "編"),
    "producer": ("producer", "監製", "製作", "監"),
}
LABEL_TO_ROLE = {lab: role for role, labs in ROLE_LABELS.items() for lab in labs}
CREDIT = re.compile(r"(\S+?)\s*[:：]\s*(.*?)(?=\s+\S+?\s*[:：]|$)")
NAME_SEP = re.compile(r"\s*[/／、,，&＆;；]\s*")


def split_names(s: str) -> list[str]:
    return [n for n in NAME_SEP.split(s.strip()) if n]


def parse_header(text: str) -> tuple[str | None, dict]:
    """(title, {role: [names]}) from a lyrics file's header, e.g. '曲：陳輝陽 詞：林夕'."""
    header, _ = split_header(text)
    title, credits = None, {}
    for ln in header:
        if not META.search(ln):
            title = title or ln
            continue
        for label, names in CREDIT.findall(ln):
            role = LABEL_TO_ROLE.get(label)
            if role and names:
                credits.setdefault(role, []).extend(split_names(names))
    return title, credits


INFO_FIELDS = {"title": ("title", "歌名"), "album": ("album", "專輯", "大碟"),
               "year": ("year", "年份", "年"), "notes": ("notes", "備註")}
LABEL_TO_FIELD = {lab: f for f, labs in INFO_FIELDS.items() for lab in labs}


def parse_info(text: str) -> tuple[dict, dict]:
    """(fields, {role: [names]}) from an info.txt of 'key: value' lines.

    Keys: title, singer, composer, lyricist, arranger, producer, album, year, notes
    (or the Chinese labels 歌名, 主唱, 曲, 詞, 編, 監製, 專輯, 年份 ...).
    """
    fields, credits = {}, {}
    for ln in text.splitlines():
        m = re.match(r"\s*([^:：]+?)\s*[:：]\s*(.*?)\s*$", ln)
        if not m or not m.group(2):
            continue
        key, val = m.group(1).lower(), m.group(2)
        if key in LABEL_TO_ROLE:
            credits.setdefault(LABEL_TO_ROLE[key], []).extend(split_names(val))
        elif key in LABEL_TO_FIELD:
            f = LABEL_TO_FIELD[key]
            if f == "year":
                digits = re.search(r"\d{4}", val)
                if digits:
                    fields["year"] = int(digits.group())
            else:
                fields[f] = val
    return fields, credits


def expand_lyrics(text: str) -> list[str]:
    """Return the lyric lines in the order they are sung, as raw text.

    - Drops a title + credits header (everything up to the last credit line near the top).
    - Drops any other credit lines.
    - Expands repeat marks: "Repeat ＊" inserts the block that started with "＊".
    """
    _, lines = split_header(text)
    out, blocks, current, last_mark = [], {}, None, None
    in_widget = False
    for ln in lines:
        if not ln:
            current = None  # a blank line ends a marked block
            in_widget = False
            continue
        if SECTION_TAG.fullmatch(ln) and not REPEAT_INSTRUCTION.search(ln) \
                and not any(c in REPEAT_MARKS for c in ln):
            current = None  # [主歌一] / [副歌] / 【Chorus】: a label, not sung
            in_widget = False
            continue
        if ln.lower() in WIDGET_STARTS:
            in_widget = True  # a lyrics site's "You might also like" box: skip to the next label
            continue
        if in_widget or META.search(ln):
            continue
        marks = [REPEAT_MARKS[c] for c in ln if c in REPEAT_MARKS]
        has_lyrics = bool(CJK.findall(REPEAT_WORD.sub("", ln)))
        if not has_lyrics and (marks or REPEAT_WORD.search(ln)):
            key = marks[0] if marks else last_mark
            m = REPEAT_COUNT.search(ln)
            if key in blocks:
                out.extend(blocks[key] * (int(m.group(1)) if m else 1))
            continue
        if marks and ln[0] in REPEAT_MARKS:
            current = last_mark = marks[0]
            blocks[current] = []
            ln = ln.lstrip("".join(REPEAT_MARKS))
        if current:
            blocks[current].append(ln)
        out.append(ln)
    return out


def clean_lyrics(text: str) -> list[str]:
    """Return sung phrases containing only Chinese characters.

    Each line is split into phrases at spaces (including full-width "　"), which
    mark breaks between sung phrases. English words, punctuation and tags such as [Chorus] are dropped.
    """
    phrases = []
    for line in expand_lyrics(text):
        for part in line.split():
            chars = "".join(CJK.findall(part))
            if chars:
                phrases.append(chars)
    return phrases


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
