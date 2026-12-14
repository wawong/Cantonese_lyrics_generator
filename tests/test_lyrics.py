import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lyricsgen.cantonese import clean_lyrics  # noqa: E402

SAMPLE = """測試歌名

曲：某甲
詞：某乙
編：某丙

第一句歌詞　第二句歌詞
第三句

＊副歌第一句
　副歌第二句

橋段一句

Repeat ＊

結尾一句 OK
"""


class LyricsTest(unittest.TestCase):
    def test_header_repeat_and_phrases(self):
        self.assertEqual(clean_lyrics(SAMPLE), [
            "第一句歌詞", "第二句歌詞", "第三句",
            "副歌第一句", "副歌第二句",
            "橋段一句",
            "副歌第一句", "副歌第二句",   # expanded from "Repeat ＊"
            "結尾一句",
        ])

    def test_repeat_variants(self):
        for rep in ("重唱＊", "＊", "(Repeat *)", "Repeat ＊ x2"):
            got = clean_lyrics(f"＊甲乙\n\n丙丁\n{rep}\n")
            n = 2 if "x2" in rep else 1
            self.assertEqual(got, ["甲乙", "丙丁"] + ["甲乙"] * n, rep)

    def test_no_header(self):
        self.assertEqual(clean_lyrics("第一句\n第二句\n"), ["第一句", "第二句"])

    def test_credit_line_in_body_is_dropped(self):
        text = "一一\n二二\n三三\n四四\n監製：某人\n五五"
        self.assertEqual(clean_lyrics(text), ["一一", "二二", "三三", "四四", "五五"])


if __name__ == "__main__":
    unittest.main()
