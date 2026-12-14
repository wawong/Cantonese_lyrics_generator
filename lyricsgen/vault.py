"""Password-encrypted SQLite database file, safe to commit to a public repo.

File format (all in one file, e.g. lyrics.db.enc):
    MAGIC (6) | salt (16) | log2(N) (1) | r (1) | p (1) | nonce (12) | AES-256-GCM ciphertext
The plaintext is the LZMA-compressed SQLite database. The key is
scrypt(password, salt, N, r, p). The header is authenticated, so any tampering
with the file is detected.

The database is decrypted into memory only, so no readable copy is written to
disk. The derived key (not the password) can be remembered per computer in the
OS keyring (Windows Credential Manager / macOS Keychain / Secret Service), or
else in ~/.cantonese_lyrics/keys.json.
"""
import base64
import getpass
import hashlib
import json
import lzma
import os
import sqlite3
import sys
from pathlib import Path

MAGIC = b"LYRDB\x01"
SALT_LEN, NONCE_LEN = 16, 12
SCRYPT = {"log2n": 17, "r": 8, "p": 1}       # ~128 MB RAM, ~0.3-0.5 s per unlock
MIN_PASSWORD = 12
SERVICE = "cantonese-lyrics-db"
KEY_FILE = Path.home() / ".cantonese_lyrics" / "keys.json"
ENV_PASSWORD = "LYRICS_DB_PASSWORD"
USE_KEYRING = True


class WrongPassword(Exception):
    pass


# --- crypto -------------------------------------------------------------------
def derive_key(password: str, salt: bytes, log2n: int, r: int, p: int) -> bytes:
    n = 1 << log2n
    return hashlib.scrypt(password.encode("utf-8"), salt=salt, n=n, r=r, p=p,
                          maxmem=256 * n * r + (1 << 20), dklen=32)


def make_header(salt, log2n, r, p, nonce) -> bytes:
    return MAGIC + salt + bytes([log2n, r, p]) + nonce


def parse_header(blob: bytes):
    """-> (salt, (log2n, r, p), nonce, header_bytes)"""
    n = len(MAGIC)
    if blob[:n] != MAGIC:
        raise ValueError("not an encrypted lyrics database (bad header)")
    salt = blob[n:n + SALT_LEN]
    log2n, r, p = blob[n + SALT_LEN:n + SALT_LEN + 3]
    end = n + SALT_LEN + 3 + NONCE_LEN
    return salt, (log2n, r, p), blob[end - NONCE_LEN:end], blob[:end]


def encrypt(plain: bytes, key: bytes, salt: bytes, params) -> bytes:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    nonce = os.urandom(NONCE_LEN)
    header = make_header(salt, *params, nonce)
    return header + AESGCM(key).encrypt(nonce, lzma.compress(plain), header)


def decrypt(blob: bytes, key: bytes) -> bytes:
    from cryptography.exceptions import InvalidTag
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    _, _, nonce, header = parse_header(blob)
    try:
        return lzma.decompress(AESGCM(key).decrypt(nonce, blob[len(header):], header))
    except InvalidTag:
        raise WrongPassword("wrong password, or the file is damaged") from None


# --- encrypted side files (audio) -----------------------------------------------------
# Encrypted with a random key kept inside the (password-encrypted) database, so a
# password change never needs to touch them.
BLOB_MAGIC = b"LYRAU\x01"


def encrypt_blob(data: bytes, key: bytes) -> bytes:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    nonce = os.urandom(NONCE_LEN)
    header = BLOB_MAGIC + nonce
    return header + AESGCM(key).encrypt(nonce, data, header)


def decrypt_blob(blob: bytes, key: bytes) -> bytes:
    from cryptography.exceptions import InvalidTag
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    if blob[:len(BLOB_MAGIC)] != BLOB_MAGIC:
        raise ValueError("not an encrypted audio file (bad header)")
    header = blob[:len(BLOB_MAGIC) + NONCE_LEN]
    try:
        return AESGCM(key).decrypt(header[len(BLOB_MAGIC):], blob[len(header):], header)
    except InvalidTag:
        raise WrongPassword("audio file does not match this database's key, or is damaged") from None


# --- remembered keys --------------------------------------------------------------
def _key_id(salt: bytes) -> str:
    return hashlib.sha256(salt).hexdigest()[:16]


def _keyring():
    if not USE_KEYRING:
        return None
    try:
        import keyring
        from keyring.backends import fail

        kr = keyring.get_keyring()
        return None if isinstance(kr, fail.Keyring) else keyring
    except Exception:  # noqa: BLE001
        return None


def _file_keys() -> dict:
    try:
        return json.loads(KEY_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def load_saved_key(salt: bytes):
    kid = _key_id(salt)
    kr = _keyring()
    if kr:
        try:
            v = kr.get_password(SERVICE, kid)
            if v:
                return base64.b64decode(v)
        except Exception:  # noqa: BLE001
            pass
    v = _file_keys().get(kid)
    return base64.b64decode(v) if v else None


def save_key(salt: bytes, key: bytes) -> str:
    kid, val = _key_id(salt), base64.b64encode(key).decode()
    kr = _keyring()
    if kr:
        try:
            kr.set_password(SERVICE, kid, val)
            return "the system keyring"
        except Exception:  # noqa: BLE001
            pass
    KEY_FILE.parent.mkdir(parents=True, exist_ok=True)
    keys = _file_keys()
    keys[kid] = val
    KEY_FILE.write_text(json.dumps(keys), encoding="utf-8")
    try:
        os.chmod(KEY_FILE.parent, 0o700)
        os.chmod(KEY_FILE, 0o600)
    except OSError:
        pass
    return str(KEY_FILE)


def forget_key(salt: bytes) -> bool:
    kid, found = _key_id(salt), False
    kr = _keyring()
    if kr:
        try:
            if kr.get_password(SERVICE, kid):
                kr.delete_password(SERVICE, kid)
                found = True
        except Exception:  # noqa: BLE001
            pass
    keys = _file_keys()
    if keys.pop(kid, None):
        KEY_FILE.write_text(json.dumps(keys), encoding="utf-8")
        found = True
    return found


# --- prompting ----------------------------------------------------------------
def _interactive() -> bool:
    return sys.stdin is not None and sys.stdin.isatty()


def ask_new_password(prompt="New database password") -> str:
    env = os.environ.get(ENV_PASSWORD)
    if env:
        return env
    if not _interactive():
        raise RuntimeError(f"No terminal to ask for a password; set {ENV_PASSWORD}.")
    print(f"Choose a password of at least {MIN_PASSWORD} characters. The encrypted file is in a "
          "public repo, so anyone can try to guess it offline: a few random words works well.")
    while True:
        pw = getpass.getpass(f"{prompt}: ")
        if len(pw) < MIN_PASSWORD:
            print(f"Too short (minimum {MIN_PASSWORD}).")
            continue
        if getpass.getpass("Repeat it: ") != pw:
            print("They don't match.")
            continue
        return pw


def maybe_remember(salt: bytes, key: bytes):
    if os.environ.get(ENV_PASSWORD) or not _interactive():
        return
    ans = input("Remember the password on this computer? Answer no on shared PCs. [y/N] ")
    if ans.strip().lower() in ("y", "yes"):
        print(f"Saved to {save_key(salt, key)}.  Undo with: python songdb.py forget-password")


def unlock(blob: bytes):
    """Find the key for an encrypted file -> (plain_bytes, key)."""
    salt, params, _, _ = parse_header(blob)
    key = load_saved_key(salt)
    if key:
        try:
            return decrypt(blob, key), key
        except WrongPassword:
            forget_key(salt)  # stale (password was changed elsewhere)
    env = os.environ.get(ENV_PASSWORD)
    if env:
        key = derive_key(env, salt, *params)
        return decrypt(blob, key), key  # raises WrongPassword
    if not _interactive():
        raise RuntimeError(f"Database is encrypted and there is no terminal; set {ENV_PASSWORD}.")
    for attempt in range(3):
        key = derive_key(getpass.getpass("Database password: "), salt, *params)
        try:
            plain = decrypt(blob, key)
        except WrongPassword:
            print("Wrong password." if attempt < 2 else "")
            continue
        maybe_remember(salt, key)
        return plain, key
    raise WrongPassword("wrong password (3 attempts)")


# --- the connection ---------------------------------------------------------------
class EncryptedConnection(sqlite3.Connection):
    """In-memory SQLite connection that re-encrypts itself to disk on every commit()."""

    def _setup(self, path: Path, key: bytes, salt: bytes, params):
        self.vault_path, self._key, self._salt, self._params = Path(path), key, salt, params
        self._hash = hashlib.sha256(self._bytes()).digest()

    def _bytes(self) -> bytes:
        try:
            return self.serialize()
        except sqlite3.OperationalError:  # a brand-new database with no pages yet
            return b""

    def commit(self):
        super().commit()
        self.save()

    def save(self, force=False):
        data = self._bytes()
        h = hashlib.sha256(data).digest()
        if not data or (h == self._hash and not force):
            return False  # empty or unchanged: leave the file alone so git sees no change
        tmp = self.vault_path.with_name(self.vault_path.name + ".tmp")
        tmp.write_bytes(encrypt(data, self._key, self._salt, self._params))
        os.replace(tmp, self.vault_path)  # atomic: a crash never leaves a half-written file
        self._hash = h
        return True

    def change_password(self, password: str):
        forget_key(self._salt)
        self._salt = os.urandom(SALT_LEN)
        self._params = (SCRYPT["log2n"], SCRYPT["r"], SCRYPT["p"])
        self._key = derive_key(password, self._salt, *self._params)
        self.save(force=True)
        return self._salt, self._key


def open_encrypted(path, initial: bytes | None = None) -> EncryptedConnection:
    """Open (or create) an encrypted database. initial = plain SQLite bytes to start from."""
    if not hasattr(sqlite3.Connection, "deserialize"):
        raise RuntimeError("Encrypted databases need Python 3.11 or newer.")
    try:
        import cryptography  # noqa: F401
    except ImportError:
        venv_py = Path(__file__).resolve().parents[1] / ".venv" / (
            "Scripts/python.exe" if os.name == "nt" else "bin/python")
        in_venv = Path(sys.prefix).resolve() == venv_py.parents[1].resolve()
        hint = ("Install it into this venv:\n"
                f"    \"{sys.executable}\" -m pip install cryptography keyring") if in_venv or not venv_py.exists() \
            else ("You are not using the project's venv. Either activate it first:\n"
                  f"    {venv_py.parents[1] / ('Scripts/activate' if os.name == 'nt' else 'bin/activate')}\n"
                  f"or run the script with its Python:\n    \"{venv_py}\" {Path(sys.argv[0]).name}")
        sys.exit(f"The 'cryptography' package is missing, so the database can't be opened.\n"
                 f"Python in use: {sys.executable}\n{hint}")
    path = Path(path)
    conn = sqlite3.connect(":memory:", factory=EncryptedConnection)
    if path.exists():
        if initial is not None:
            raise FileExistsError(f"{path} already exists")
        blob = path.read_bytes()
        plain, key = unlock(blob)
        salt, params, _, _ = parse_header(blob)
        conn.deserialize(plain)
        conn._setup(path, key, salt, params)
        return conn

    print(f"Creating a new encrypted database: {path}")
    pw = ask_new_password()
    salt = os.urandom(SALT_LEN)
    params = (SCRYPT["log2n"], SCRYPT["r"], SCRYPT["p"])
    key = derive_key(pw, salt, *params)
    if initial is not None:
        conn.deserialize(initial)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn._setup(path, key, salt, params)
    conn.save(force=True)
    maybe_remember(salt, key)
    return conn
