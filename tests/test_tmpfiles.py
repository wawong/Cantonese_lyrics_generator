import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lyricsgen import tmpfiles  # noqa: E402


class TmpfilesTest(unittest.TestCase):
    def test_parse_code(self):
        for text in ("w3AyC0JwXDv1",
                     "https://tmpfiles.org/w3AyC0JwXDv1/lyrics.db.enc",
                     "https//tmpfiles/org/w3AyC0JwXDv1/lyrics.db.enc",       # typed by hand
                     "https://tmpfiles.org/dl/w3AyC0JwXDv1/lyrics.db.enc",
                     " tmpfiles.org/w3AyC0JwXDv1/lyrics.db.enc "):
            self.assertEqual(tmpfiles.parse_code(text), "w3AyC0JwXDv1", text)
        self.assertEqual(tmpfiles.parse_code("https://tmpfiles.org/12345678/x.enc"), "12345678")
        with self.assertRaises(ValueError):
            tmpfiles.parse_code("https://tmpfiles.org/")

    def test_find_download_link(self):
        html = ('<a href="https://tmpfiles.org/">x</a> <a href="https://tmpfiles.org/dl/'
                '1797243377.f90b88a18d508a20/w3AyC0JwXDv1/lyrics.db.enc" class="btn">Download</a>')
        self.assertEqual(tmpfiles.find_download_link(html, "w3AyC0JwXDv1"),
                         "https://tmpfiles.org/dl/1797243377.f90b88a18d508a20/w3AyC0JwXDv1/lyrics.db.enc")
        self.assertIsNone(tmpfiles.find_download_link("<html>gone</html>", "w3AyC0JwXDv1"))

    def test_multipart_body(self):
        body, ctype = tmpfiles._multipart("file", "lyrics.db.enc", b"LYRDB\x01data")
        boundary = ctype.split("boundary=")[1]
        self.assertTrue(body.startswith(f"--{boundary}\r\n".encode()))
        self.assertIn(b'name="file"; filename="lyrics.db.enc"', body)
        self.assertIn(b"LYRDB\x01data\r\n--" + boundary.encode() + b"--", body)


if __name__ == "__main__":
    unittest.main()
