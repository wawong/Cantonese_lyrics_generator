import json
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lyricsgen import db  # noqa: E402
from lyricsgen.cantonese import parse_header, parse_info  # noqa: E402
from lyricsgen.dataset import build, make_prompt, melody_lines, split_songs  # noqa: E402


def fake_phrase(text, base_midi=60.0, start=0.0, unpitched=()):
    chars = []
    for i, c in enumerate(text):
        chars.append({"c": c, "jp": "aa1", "tone": 1, "cls": 4,
                      "start": start + i * 0.3, "end": start + i * 0.3 + 0.3,
                      "midi": None if i in unpitched else base_midi + i})
    return {"text": text, "chars": chars}


class DbTest(unittest.TestCase):
    def setUp(self):
        self.conn = db.connect(":memory:")

    def add_song(self, slug, match=0.9, phrases=None, **fields):
        sid = db.upsert_song(self.conn, slug, **fields)
        db.save_alignment(self.conn, sid, phrases or [fake_phrase("一二三四"), fake_phrase("五六七")],
                          match, 1.0, "large-v3", [["一", 0.0, 0.3]], [60.0, float("nan"), 62.5])
        return sid

    def test_upsert_and_credits(self):
        sid = db.upsert_song(self.conn, "s1", title="歌")
        self.assertEqual(db.upsert_song(self.conn, "s1", year=2000), sid)
        db.set_credits(self.conn, sid, "composer", ["甲", "乙"])
        db.set_credits(self.conn, sid, "composer", ["丙"], only_if_empty=True)  # kept
        db.set_credits(self.conn, sid, "singer", ["丁"])
        c = db.credits_of(self.conn, sid)
        self.assertEqual(c["composer"], ["甲", "乙"])
        self.assertEqual(c["singer"], ["丁"])
        with self.assertRaises(ValueError):
            db.set_credits(self.conn, sid, "drummer", ["x"])
        with self.assertRaises(ValueError):
            db.upsert_song(self.conn, "s1", bogus=1)

    def test_same_person_shared_across_songs(self):
        a, b = db.upsert_song(self.conn, "a"), db.upsert_song(self.conn, "b")
        db.set_credits(self.conn, a, "lyricist", ["林夕"])
        db.set_credits(self.conn, b, "lyricist", ["林夕"])
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM people").fetchone()[0], 1)

    def test_alignment_roundtrip_and_replace(self):
        sid = self.add_song("s1")
        pitch = db.load_pitch(self.conn, sid)
        self.assertEqual(pitch[0], 60.0)
        self.assertTrue(math.isnan(pitch[1]))
        self.assertEqual(db.load_asr(self.conn, sid), [["一", 0.0, 0.3]])
        # Re-align without new asr/pitch keeps the stored ones and replaces phrases.
        db.save_alignment(self.conn, sid, [fake_phrase("甲乙")], 0.8, 1.0)
        self.assertEqual([t for t, _ in db.song_phrases(self.conn, sid)], ["甲乙"])
        self.assertIsNotNone(db.load_pitch(self.conn, sid))
        self.assertIsNotNone(db.load_asr(self.conn, sid))
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM syllables").fetchone()[0], 2)

    def test_delete_song_cascades(self):
        sid = self.add_song("s1")
        db.set_credits(self.conn, sid, "singer", ["甲"])
        self.conn.execute("DELETE FROM songs WHERE id = ?", (sid,))
        for table in ("phrases", "syllables", "alignments", "credits"):
            self.assertEqual(self.conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0], 0, table)

    def test_build_filters_and_splits(self):
        for i in range(12):
            self.add_song(f"song{i:02d}")
        self.add_song("bad_match", match=0.2)
        self.add_song("excluded", excluded=1)
        self.add_song("unpitched", phrases=[fake_phrase("一二三四五", unpitched=(0, 1, 2))])
        train, val, splits = build(self.conn)
        slugs = {r["slug"] for r in db.training_songs(self.conn)}
        self.assertNotIn("bad_match", slugs)
        self.assertNotIn("excluded", slugs)
        self.assertEqual(sum(s == "val" for s in splits.values()), 1)
        self.assertEqual(len(train) + len(val), 12 * 2)   # 'unpitched' phrase filtered out
        self.assertIn("上句：一二三四", val[1]["prompt"] if val else train[1]["prompt"])

    def test_split_is_deterministic_and_by_song(self):
        songs = [{"id": i, "slug": f"s{i}"} for i in range(20)]
        self.assertEqual(split_songs(songs), split_songs(list(reversed(songs))))
        self.assertEqual(sum(v == "val" for v in split_songs(songs).values()), 2)
        self.assertEqual(split_songs(songs[:1]), {0: "train"})

    def test_prompt_format(self):
        h, s, d = melody_lines([60.0, 62.0, None, 59.0], [0.1, 0.4, 0.3, 0.9])
        self.assertEqual(h, "1 3 ? 0")
        self.assertEqual(s, "· +2 ? -3")
        self.assertEqual(d, "短 中 中 長")
        p = make_prompt(None, [60.0, 60.0], [0.3, 0.3])
        self.assertTrue(p.startswith("上句：無\n字數：2\n") and p.endswith("歌詞："))

    def test_training_run_recorded(self):
        sid = self.add_song("s1")
        rid = db.start_run(self.conn, "base", {"lr": 1}, {sid: "train"}, "models/x", 2)
        db.finish_run(self.conn, rid, "done", {"tone_agreement": 0.8})
        r = self.conn.execute("SELECT * FROM training_runs WHERE id = ?", (rid,)).fetchone()
        self.assertEqual(r["status"], "done")
        self.assertEqual(json.loads(r["metrics_json"]), {"tone_agreement": 0.8})
        self.assertEqual(self.conn.execute("SELECT split FROM training_run_songs").fetchone()[0], "train")


class SamplesTest(unittest.TestCase):
    def test_save_and_cascade(self):
        conn = db.connect(":memory:")
        sid = db.upsert_song(conn, "s1")
        rid = db.start_run(conn, "base", {}, {sid: "train"}, "models/x", 2)
        db.save_samples(conn, rid, [("p1", "我愛你", "你愛我", "天天見", sid), ("p2", "甲乙", "丙丁", "戊己", sid)])
        db.save_samples(conn, rid, [("p1", "我愛你", "你愛我", "天天見", sid)])   # replaces, not appends
        rows = conn.execute("SELECT idx, real, raw, steered FROM training_samples").fetchall()
        self.assertEqual([tuple(r) for r in rows], [(0, "我愛你", "你愛我", "天天見")])
        conn.execute("DELETE FROM training_runs WHERE id = ?", (rid,))
        self.assertEqual(conn.execute("SELECT COUNT(*) FROM training_samples").fetchone()[0], 0)


class DbPathTest(unittest.TestCase):
    def test_relative_paths_resolve_from_repo(self):
        import os
        from unittest import mock

        root = Path(__file__).resolve().parents[1]
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("LYRICS_DB", None)
            self.assertEqual(db.resolve(), root / "lyrics.db.enc")
            self.assertEqual(db.resolve("x/my.db"), root / "x" / "my.db")
            self.assertEqual(db.resolve("../outside/my.db"), root.parent / "outside" / "my.db")
            os.environ["LYRICS_DB"] = "../env/lyrics.db"
            self.assertEqual(db.resolve(), root.parent / "env" / "lyrics.db")
            self.assertEqual(db.resolve("cli.db"), root / "cli.db")       # --db beats LYRICS_DB
        absolute = Path("/abs/lyrics.db").resolve()
        self.assertEqual(db.resolve(absolute), absolute)


class MetadataParseTest(unittest.TestCase):
    def test_header(self):
        title, c = parse_header("歌名\n\n曲：甲 詞：乙/丙\n監製：丁、戊\n和音：己\n\n歌詞一")
        self.assertEqual(title, "歌名")
        self.assertEqual(c, {"composer": ["甲"], "lyricist": ["乙", "丙"], "producer": ["丁", "戊"]})

    def test_no_header(self):
        self.assertEqual(parse_header("歌詞一\n歌詞二"), (None, {}))

    def test_info(self):
        f, c = parse_info("title: 歌\nsinger: 甲 / 乙\n專輯：Album: Two\nyear: 2000年\nfoo: bar\n曲：丙")
        self.assertEqual(f, {"title": "歌", "album": "Album: Two", "year": 2000})
        self.assertEqual(c, {"singer": ["甲", "乙"], "composer": ["丙"]})


if __name__ == "__main__":
    unittest.main()
