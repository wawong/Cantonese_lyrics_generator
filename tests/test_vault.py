import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    import cryptography  # noqa: F401
except ImportError:  # pragma: no cover
    raise unittest.SkipTest("cryptography not installed")

from lyricsgen import db, vault  # noqa: E402

PW = "correct horse battery staple"


class VaultTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.path = self.tmp / "lyrics.db.enc"
        patches = [
            mock.patch.object(vault, "KEY_FILE", self.tmp / "home" / "keys.json"),
            mock.patch.object(vault, "USE_KEYRING", False),
            mock.patch.dict(vault.SCRYPT, {"log2n": 14}),        # fast for tests
            mock.patch.dict(os.environ, {vault.ENV_PASSWORD: PW}),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def test_roundtrip_and_ciphertext_is_unreadable(self):
        conn = db.connect(self.path)
        sid = db.upsert_song(conn, "k_song", title="K歌之王", lyrics_raw="我唱得不夠動人你別皺眉")
        db.set_credits(conn, sid, "lyricist", ["林夕"])
        conn.commit()
        conn.close()

        blob = self.path.read_bytes()
        self.assertTrue(blob.startswith(vault.MAGIC))
        for secret in ("K歌之王", "林夕", "我唱得", "k_song", "SQLite format"):
            self.assertNotIn(secret.encode("utf-8"), blob, secret)

        conn = db.connect(self.path)
        sid = db.song_id(conn, "k_song")
        self.assertEqual(db.credits_of(conn, sid)["lyricist"], ["林夕"])

    def test_wrong_password_rejected(self):
        db.connect(self.path).close()
        with mock.patch.dict(os.environ, {vault.ENV_PASSWORD: "wrong password!!"}):
            with self.assertRaises(vault.WrongPassword):
                db.connect(self.path)

    def test_tampering_detected(self):
        db.connect(self.path).close()
        blob = bytearray(self.path.read_bytes())
        blob[-5] ^= 1
        self.path.write_bytes(bytes(blob))
        with self.assertRaises(vault.WrongPassword):
            db.connect(self.path)

    def test_unchanged_database_is_not_rewritten(self):
        conn = db.connect(self.path)
        db.upsert_song(conn, "s1")
        conn.commit()
        before = self.path.read_bytes()
        conn.commit()                                   # nothing changed
        conn.execute("SELECT * FROM songs").fetchall()  # reads don't count
        conn.commit()
        conn.close()
        db.connect(self.path).close()                   # reopening doesn't rewrite either
        self.assertEqual(self.path.read_bytes(), before)

    def test_rewriting_same_values_does_not_touch_file(self):
        conn = db.connect(self.path)
        sid = db.upsert_song(conn, "s1", title="歌", lyrics_raw="一二三")
        db.set_credits(conn, sid, "composer", ["甲", "乙"])
        conn.commit()
        before = self.path.read_bytes()
        db.upsert_song(conn, "s1", title="歌", lyrics_raw="一二三")   # what a re-register does
        db.set_credits(conn, sid, "composer", ["甲", "乙"])
        db.set_credits(conn, sid, "composer", ["丙"], only_if_empty=True)
        conn.commit()
        self.assertEqual(self.path.read_bytes(), before)
        db.upsert_song(conn, "s1", title="新歌")                       # a real change is saved
        conn.commit()
        self.assertNotEqual(self.path.read_bytes(), before)

    def test_no_plaintext_files_left_behind(self):
        conn = db.connect(self.path)
        db.upsert_song(conn, "s1")
        conn.commit()
        conn.close()
        self.assertEqual(sorted(p.name for p in self.tmp.iterdir() if p.is_file()), ["lyrics.db.enc"])

    def test_remembered_key_used_without_password(self):
        conn = db.connect(self.path)
        salt = vault.parse_header(self.path.read_bytes())[0]
        where = vault.save_key(salt, conn._key)
        self.assertEqual(Path(where), vault.KEY_FILE)
        self.assertNotIn(PW, vault.KEY_FILE.read_text())   # the key is stored, not the password
        conn.close()
        with mock.patch.dict(os.environ, {}, clear=True):   # no password available at all
            db.connect(self.path).close()
            self.assertTrue(vault.forget_key(salt))
            with self.assertRaises(RuntimeError):              # now it would have to ask
                with mock.patch.object(vault, "_interactive", return_value=False):
                    db.connect(self.path)

    def test_change_password(self):
        conn = db.connect(self.path)
        db.upsert_song(conn, "s1")
        conn.commit()
        conn.change_password("a brand new password")
        conn.close()
        with self.assertRaises(vault.WrongPassword):
            db.connect(self.path)
        with mock.patch.dict(os.environ, {vault.ENV_PASSWORD: "a brand new password"}):
            self.assertIsNotNone(db.song_id(db.connect(self.path), "s1"))

    def test_import_plain(self):
        plain = self.tmp / "old.db"
        c = db.connect(plain)
        db.upsert_song(c, "old_song")
        c.commit()
        data = sqlite3.connect(str(plain)).serialize()
        vault.open_encrypted(self.path, initial=data).close()
        self.assertIsNotNone(db.song_id(db.connect(self.path), "old_song"))
        with self.assertRaises(FileExistsError):
            vault.open_encrypted(self.path, initial=data)

    def test_plain_path_still_plain(self):
        p = self.tmp / "plain.db"
        c = db.connect(p)
        db.upsert_song(c, "x")
        c.commit()
        self.assertTrue(p.read_bytes().startswith(b"SQLite format 3"))


if __name__ == "__main__":
    unittest.main()
