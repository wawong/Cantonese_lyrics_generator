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

    def test_audio_pack_unpack(self):
        from lyricsgen import audiostore

        song = self.tmp / "song.mp3"
        song.write_bytes(b"ID3 fake mp3 audio K\xe6\xad\x8c" * 1000)
        conn = db.connect(self.path)
        db.upsert_song(conn, "k_song")
        rel, size = audiostore.pack(conn, "k_song", song, self.tmp)
        conn.commit()
        self.assertEqual(rel, "audio/k_song.enc")
        blob = (self.tmp / rel).read_bytes()
        self.assertNotIn(b"ID3 fake", blob)                       # encrypted
        conn.close()

        conn = db.connect(self.path)                              # reopen with the password
        out = audiostore.unpack(conn, "k_song", self.tmp / "cache", self.tmp)
        self.assertEqual(out.name, "packed.mp3")
        self.assertEqual(out.read_bytes(), song.read_bytes())

        # Audio from another database (different key) is rejected.
        other = db.connect(self.tmp / "other.db.enc")
        db.upsert_song(other, "k_song", audio_file=rel, audio_ext=".mp3")
        with self.assertRaises(vault.WrongPassword):
            audiostore.unpack(other, "k_song", self.tmp / "cache2", self.tmp)

    def test_audio_survives_password_change(self):
        from lyricsgen import audiostore

        song = self.tmp / "s.flac"
        song.write_bytes(b"fLaC" + os.urandom(5000))
        conn = db.connect(self.path)
        db.upsert_song(conn, "s")
        audiostore.pack(conn, "s", song, self.tmp)
        conn.commit()
        enc_before = (self.tmp / "audio/s.enc").read_bytes()
        conn.change_password("another long password")
        conn.close()
        self.assertEqual((self.tmp / "audio/s.enc").read_bytes(), enc_before)  # untouched
        with mock.patch.dict(os.environ, {vault.ENV_PASSWORD: "another long password"}):
            conn = db.connect(self.path)
            out = audiostore.unpack(conn, "s", self.tmp / "c", self.tmp)
            self.assertEqual(out.read_bytes(), song.read_bytes())

    def test_unpack_detects_stale_audio_file(self):
        from lyricsgen import audiostore

        a, b = self.tmp / "a.mp3", self.tmp / "b.mp3"
        a.write_bytes(b"A" * 100)
        b.write_bytes(b"B" * 100)
        conn = db.connect(self.path)
        db.upsert_song(conn, "s")
        audiostore.pack(conn, "s", a, self.tmp)
        saved = (self.tmp / "audio/s.enc").read_bytes()
        audiostore.pack(conn, "s", b, self.tmp)
        (self.tmp / "audio/s.enc").write_bytes(saved)            # old file, newer database
        with self.assertRaises(ValueError):
            audiostore.unpack(conn, "s", self.tmp / "c", self.tmp)

    def test_v1_database_is_upgraded(self):
        p = self.tmp / "v1.db"
        c = sqlite3.connect(str(p))
        c.executescript("CREATE TABLE songs (id INTEGER PRIMARY KEY, slug TEXT NOT NULL UNIQUE, "
                        "title TEXT, lyrics_raw TEXT); PRAGMA user_version = 1;")
        c.execute("INSERT INTO songs (slug, title) VALUES ('old', 'x')")
        c.commit()
        c.close()
        conn = db.connect(p)
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(songs)")}
        self.assertTrue({"audio_file", "audio_ext", "audio_sha256"} <= cols)
        self.assertEqual(conn.execute("PRAGMA user_version").fetchone()[0], db.SCHEMA_VERSION)
        self.assertIsNotNone(db.song_id(conn, "old"))

    def test_plain_path_still_plain(self):
        p = self.tmp / "plain.db"
        c = db.connect(p)
        db.upsert_song(c, "x")
        c.commit()
        self.assertTrue(p.read_bytes().startswith(b"SQLite format 3"))


if __name__ == "__main__":
    unittest.main()
