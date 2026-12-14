"""Anonymous transfer of the encrypted database through tmpfiles.org (stdlib only).

Files expire 60 minutes after upload. Only encrypted files should go through it.
"""
import http.cookiejar
import json
import os
import re
import urllib.request
import uuid

UPLOAD_URL = "https://tmpfiles.org/api/v1/upload"
PAGE_URL = "https://tmpfiles.org/{code}/{name}"
UA = "Mozilla/5.0 (lyricsgen file transfer)"
CODE = re.compile(r"[A-Za-z0-9]{6,}")


def _multipart(field, filename, data):
    boundary = uuid.uuid4().hex
    head = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"{field}\"; "
            f"filename=\"{filename}\"\r\nContent-Type: application/octet-stream\r\n\r\n").encode()
    return head + data + f"\r\n--{boundary}--\r\n".encode(), f"multipart/form-data; boundary={boundary}"


def code_from_url(url: str) -> str:
    """'https://tmpfiles.org/w3AyC0JwXDv1/lyrics.db.enc' -> 'w3AyC0JwXDv1'."""
    path = re.sub(r"^\w+:/*[^/]+", "", url.strip())     # drop scheme and host
    parts = [p for p in path.split("/") if p and p != "dl"]
    for p in parts:
        if CODE.fullmatch(p):
            return p
    raise ValueError(f"no file code in {url!r}")


def parse_code(text: str) -> str:
    """Accept a bare code or a (possibly mistyped) link and return the code."""
    text = text.strip()
    if CODE.fullmatch(text):
        return text
    return code_from_url(text.replace("tmpfiles/org", "tmpfiles.org").replace("https//", "https://"))


def upload(path) -> str:
    """Upload a file; returns its code."""
    with open(path, "rb") as f:
        data = f.read()
    body, ctype = _multipart("file", os.path.basename(path), data)
    req = urllib.request.Request(UPLOAD_URL, data=body, method="POST",
                                 headers={"Content-Type": ctype, "User-Agent": UA})
    with urllib.request.urlopen(req, timeout=300) as r:
        reply = json.loads(r.read().decode("utf-8"))
    if reply.get("status") != "success":
        raise RuntimeError(f"upload failed: {reply}")
    return code_from_url(reply["data"]["url"])


def find_download_link(page_html: str, code: str):
    m = re.search(r'https://tmpfiles\.org/dl/[^"\'\s<>]*' + re.escape(code) + r'/[^"\'\s<>]+', page_html)
    return m.group(0) if m else None


def download(code: str, name: str = "lyrics.db.enc") -> bytes:
    """Download by code. The site serves a page first; the real link needs its cookies."""
    jar = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))
    page_url = PAGE_URL.format(code=code, name=name)
    req = urllib.request.Request(page_url, headers={"User-Agent": UA})
    with opener.open(req, timeout=60) as r:
        html = r.read().decode("utf-8", errors="replace")
    link = find_download_link(html, code)
    if not link:
        raise RuntimeError("file not found on tmpfiles.org (wrong code, or it expired after 60 minutes)")
    req = urllib.request.Request(link, headers={"User-Agent": UA, "Referer": page_url})
    with opener.open(req, timeout=300) as r:
        return r.read()
