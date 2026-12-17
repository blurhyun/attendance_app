"""SQLite persistence layer.

All SQL lives in this module.  The rest of the application talks to the
:class:`Database` class, which opens a short-lived connection per operation so it
is safe to call from the Tk thread *and* worker threads.

Tables: ``users``, ``face_encodings``, ``attendance``, ``failed_logs``,
``admins`` (+ a tiny ``settings`` key/value table).

Only face *embeddings* are stored (as float32 BLOBs) - never raw photos.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import re
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterator, Optional, Sequence

import numpy as np

import config

try:  # bcrypt is preferred; hashlib-PBKDF2 is the automatic fallback.
    import bcrypt  # type: ignore
except Exception:  # pragma: no cover - depends on the environment
    bcrypt = None  # type: ignore

TIME_FORMAT = "%Y-%m-%d %H:%M:%S"


# --------------------------------------------------------------------------- #
# Errors and records
# --------------------------------------------------------------------------- #
class DatabaseError(Exception):
    """Base class for domain errors raised by :class:`Database`."""


class DuplicatePhoneError(DatabaseError):
    """The phone number is already registered."""


class ValidationError(DatabaseError):
    """User supplied data is invalid (message is Lao, ready to display)."""


@dataclass(frozen=True)
class User:
    """A registered person."""

    id: int
    user_code: str
    full_name: str
    phone: str
    created_at: str


@dataclass(frozen=True)
class AttendanceResult:
    """Outcome of :meth:`Database.record_attendance`."""

    action: str          # "IN" or "OUT"
    timestamp: str
    user: User


# --------------------------------------------------------------------------- #
# Validation helpers (pure functions, easy to unit test)
# --------------------------------------------------------------------------- #
def normalize_phone(raw: str) -> str:
    """Strip separators and convert ``+856`` / ``+66`` prefixes to a leading 0."""
    digits = re.sub(r"[\s\-().]", "", raw or "")
    if digits.startswith("+856"):
        digits = "0" + digits[4:]
    elif digits.startswith("856") and len(digits) in (11, 12, 13):
        digits = "0" + digits[3:]
    elif digits.startswith("+66"):
        digits = "0" + digits[3:]
    elif digits.startswith("66") and len(digits) in (11, 12):
        digits = "0" + digits[2:]
    return digits


def validate_phone(raw: str) -> str:
    """Return the normalised phone number or raise :class:`ValidationError`."""
    phone = normalize_phone(raw)
    if not re.fullmatch(config.PHONE_PATTERN, phone):
        raise ValidationError(
            "ຮູບແບບເບີໂທລະສັບບໍ່ຖືກຕ້ອງ (ຕ້ອງຂຶ້ນຕົ້ນດ້ວຍ 0 ແລະ ມີ 9-11 ຕົວເລກ)")
    return phone


def validate_name(raw: str) -> str:
    """Return the cleaned full name or raise :class:`ValidationError`."""
    name = re.sub(r"\s+", " ", (raw or "").strip())
    if len(name) < config.NAME_MIN_LENGTH:
        raise ValidationError("ກະລຸນາປ້ອນຊື່ ແລະ ນາມສະກຸນ")
    if len(name) > config.NAME_MAX_LENGTH:
        raise ValidationError(f"ຊື່ຍາວເກີນໄປ (ສູງສຸດ {config.NAME_MAX_LENGTH} ຕົວອັກສອນ)")
    if re.search(r"[\d_@#$%^&*=+<>/\\|{}\[\]]", name):
        raise ValidationError("ຊື່ຕ້ອງບໍ່ມີຕົວເລກ ຫຼື ສັນຍະລັກພິເສດ")
    return name


# --------------------------------------------------------------------------- #
# Password hashing
# --------------------------------------------------------------------------- #
def hash_password(password: str) -> str:
    """Hash a password with bcrypt (or salted PBKDF2-SHA256 as a fallback).

    The scheme is encoded in the stored string so verification is automatic:
    ``bcrypt$<hash>`` or ``pbkdf2$<iterations>$<salt-hex>$<hash-hex>``.
    """
    if bcrypt is not None:
        hashed = bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt())
        return "bcrypt$" + hashed.decode("ascii")
    iterations = 240_000
    salt = os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return f"pbkdf2${iterations}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    """Check ``password`` against a string produced by :func:`hash_password`."""
    try:
        scheme, _, rest = stored.partition("$")
        if scheme == "bcrypt":
            if bcrypt is None:
                return False
            return bcrypt.checkpw(password.encode("utf-8"), rest.encode("ascii"))
        if scheme == "pbkdf2":
            iterations_s, salt_hex, digest_hex = rest.split("$")
            digest = hashlib.pbkdf2_hmac(
                "sha256", password.encode("utf-8"),
                bytes.fromhex(salt_hex), int(iterations_s))
            return hmac.compare_digest(digest.hex(), digest_hex)
    except (ValueError, TypeError):
        return False
    return False


# --------------------------------------------------------------------------- #
# Database
# --------------------------------------------------------------------------- #
SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS users (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    user_code   TEXT UNIQUE,
    full_name   TEXT NOT NULL,
    phone       TEXT NOT NULL UNIQUE,
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS face_encodings (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id     INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    backend     TEXT NOT NULL,
    encoding    BLOB NOT NULL,
    created_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_face_user ON face_encodings(user_id);

CREATE TABLE IF NOT EXISTS attendance (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id     INTEGER REFERENCES users(id) ON DELETE SET NULL,
    user_code   TEXT NOT NULL,
    full_name   TEXT NOT NULL,
    action      TEXT NOT NULL CHECK (action IN ('IN', 'OUT')),
    timestamp   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_att_time ON attendance(timestamp);
CREATE INDEX IF NOT EXISTS idx_att_user ON attendance(user_code);

CREATE TABLE IF NOT EXISTS failed_logs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    user_code   TEXT,
    reason      TEXT NOT NULL,
    detail      TEXT,
    timestamp   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS admins (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    username      TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS settings (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.now().strftime(TIME_FORMAT)


class Database:
    """Thin repository around an SQLite file."""

    def __init__(self, path: Path | str = config.DB_PATH) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    # ------------------------------------------------------------------ #
    # plumbing
    # ------------------------------------------------------------------ #
    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Yield a connection that commits on success and always closes."""
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def initialize(self) -> None:
        """Create tables and the default admin account if missing."""
        with self._connect() as conn:
            conn.executescript(SCHEMA)
            row = conn.execute("SELECT COUNT(*) AS n FROM admins").fetchone()
            if row["n"] == 0:
                conn.execute(
                    "INSERT INTO admins (username, password_hash, created_at) "
                    "VALUES (?, ?, ?)",
                    (config.DEFAULT_ADMIN_USERNAME,
                     hash_password(config.DEFAULT_ADMIN_PASSWORD), _now()))

    @staticmethod
    def _to_user(row: sqlite3.Row) -> User:
        return User(row["id"], row["user_code"], row["full_name"],
                    row["phone"], row["created_at"])

    # ------------------------------------------------------------------ #
    # users
    # ------------------------------------------------------------------ #
    def phone_exists(self, phone: str, exclude_user_id: Optional[int] = None) -> bool:
        """Return True if ``phone`` belongs to a user other than ``exclude_user_id``."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id FROM users WHERE phone = ? AND id != ?",
                (normalize_phone(phone), exclude_user_id or -1)).fetchone()
        return row is not None

    def create_user(self, full_name: str, phone: str,
                    encodings: Sequence[np.ndarray], backend: str) -> User:
        """Insert a user with its face embeddings in ONE transaction.

        The ``USR-0001`` style code is derived from the autoincrement id, so it
        is unique by construction.
        """
        name = validate_name(full_name)
        phone_n = validate_phone(phone)
        if not encodings:
            raise ValidationError("ບໍ່ມີຂໍ້ມູນໃບໜ້າ")
        try:
            with self._connect() as conn:
                cur = conn.execute(
                    "INSERT INTO users (full_name, phone, created_at) VALUES (?, ?, ?)",
                    (name, phone_n, _now()))
                user_id = int(cur.lastrowid)
                code = f"{config.USER_CODE_PREFIX}{user_id:04d}"
                conn.execute("UPDATE users SET user_code = ? WHERE id = ?",
                             (code, user_id))
                conn.executemany(
                    "INSERT INTO face_encodings (user_id, backend, encoding, created_at) "
                    "VALUES (?, ?, ?, ?)",
                    [(user_id, backend,
                      np.asarray(e, dtype=np.float32).tobytes(), _now())
                     for e in encodings])
                row = conn.execute("SELECT * FROM users WHERE id = ?",
                                   (user_id,)).fetchone()
            return self._to_user(row)
        except sqlite3.IntegrityError as exc:
            raise DuplicatePhoneError("ເບີໂທລະສັບນີ້ຖືກລົງທະບຽນແລ້ວ") from exc

    def get_user_by_code(self, user_code: str) -> Optional[User]:
        """Look a user up by ``USR-0001``; ``None`` if unknown."""
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE user_code = ?",
                               (user_code,)).fetchone()
        return self._to_user(row) if row else None

    def get_user(self, user_id: int) -> Optional[User]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE id = ?",
                               (user_id,)).fetchone()
        return self._to_user(row) if row else None

    def list_users(self, search: str = "") -> list[User]:
        """Return users, optionally filtered by name / phone / code substring."""
        like = f"%{search.strip()}%"
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM users WHERE full_name LIKE ? OR phone LIKE ? "
                "OR user_code LIKE ? ORDER BY id", (like, like, like)).fetchall()
        return [self._to_user(r) for r in rows]

    def update_user(self, user_id: int, full_name: str, phone: str) -> None:
        """Edit name / phone with the same validation as registration."""
        name = validate_name(full_name)
        phone_n = validate_phone(phone)
        try:
            with self._connect() as conn:
                conn.execute(
                    "UPDATE users SET full_name = ?, phone = ? WHERE id = ?",
                    (name, phone_n, user_id))
                conn.execute(
                    "UPDATE attendance SET full_name = ? WHERE user_id = ?",
                    (name, user_id))
        except sqlite3.IntegrityError as exc:
            raise DuplicatePhoneError("ເບີໂທລະສັບນີ້ຖືກໃຊ້ໂດຍຜູ້ໃຊ້ອື່ນແລ້ວ") from exc

    def delete_user(self, user_id: int, purge_history: bool = False) -> None:
        """Delete a user and their face data (cascade).

        ``purge_history=False`` keeps attendance rows (the name/code snapshot is
        preserved, only the link is cleared).  ``purge_history=True`` implements
        the privacy "delete my data" request: attendance rows and failed-log
        entries that mention the user's code are erased as well, and the QR
        PNG on disk is removed.
        """
        user = self.get_user(user_id)
        if user is None:
            return
        with self._connect() as conn:
            if purge_history:
                conn.execute("DELETE FROM attendance WHERE user_id = ? OR user_code = ?",
                             (user_id, user.user_code))
                conn.execute("DELETE FROM failed_logs WHERE user_code = ?",
                             (user.user_code,))
            conn.execute("DELETE FROM face_encodings WHERE user_id = ?", (user_id,))
            conn.execute("DELETE FROM users WHERE id = ?", (user_id,))
        qr_file = config.QR_DIR / f"{user.user_code}.png"
        try:
            qr_file.unlink(missing_ok=True)
        except OSError:
            pass

    # ------------------------------------------------------------------ #
    # face encodings
    # ------------------------------------------------------------------ #
    def get_encodings(self, user_id: int, backend: Optional[str] = None
                      ) -> list[np.ndarray]:
        """Return the stored embeddings of a user (optionally for one backend)."""
        sql = "SELECT encoding FROM face_encodings WHERE user_id = ?"
        params: list = [user_id]
        if backend:
            sql += " AND backend = ?"
            params.append(backend)
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [np.frombuffer(r["encoding"], dtype=np.float32).copy() for r in rows]

    def count_encodings(self, user_id: int) -> int:
        with self._connect() as conn:
            return int(conn.execute(
                "SELECT COUNT(*) AS n FROM face_encodings WHERE user_id = ?",
                (user_id,)).fetchone()["n"])

    # ------------------------------------------------------------------ #
    # attendance
    # ------------------------------------------------------------------ #
    def seconds_since_last_scan(self, user_id: int) -> Optional[float]:
        """Seconds since the user's last attendance record, or ``None``."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT timestamp FROM attendance WHERE user_id = ? "
                "ORDER BY id DESC LIMIT 1", (user_id,)).fetchone()
        if not row:
            return None
        return (datetime.now() - datetime.strptime(row["timestamp"], TIME_FORMAT)
                ).total_seconds()

    def next_action(self, user_id: int) -> str:
        """Return ``"IN"`` or ``"OUT"`` - the toggle for this user *today*."""
        today = datetime.now().strftime("%Y-%m-%d")
        with self._connect() as conn:
            row = conn.execute(
                "SELECT action FROM attendance WHERE user_id = ? "
                "AND timestamp >= ? ORDER BY id DESC LIMIT 1",
                (user_id, today + " 00:00:00")).fetchone()
        return "OUT" if row and row["action"] == "IN" else "IN"

    def record_attendance(self, user: User) -> AttendanceResult:
        """Insert a check-in or check-out (auto toggled) for ``user``."""
        action = self.next_action(user.id)
        ts = _now()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO attendance (user_id, user_code, full_name, action, timestamp) "
                "VALUES (?, ?, ?, ?, ?)",
                (user.id, user.user_code, user.full_name, action, ts))
        return AttendanceResult(action, ts, user)

    def query_attendance(self, date_from: Optional[str] = None,
                         date_to: Optional[str] = None,
                         user_code: Optional[str] = None) -> list[sqlite3.Row]:
        """Attendance rows filtered by inclusive ``YYYY-MM-DD`` dates and user."""
        sql = ("SELECT id, user_code, full_name, action, timestamp "
               "FROM attendance WHERE 1=1")
        params: list = []
        if date_from:
            sql += " AND timestamp >= ?"
            params.append(f"{date_from} 00:00:00")
        if date_to:
            sql += " AND timestamp <= ?"
            params.append(f"{date_to} 23:59:59")
        if user_code:
            sql += " AND user_code = ?"
            params.append(user_code)
        sql += " ORDER BY timestamp DESC, id DESC"
        with self._connect() as conn:
            return conn.execute(sql, params).fetchall()

    def attendance_per_day(self, date_from: str, date_to: str
                           ) -> list[tuple[str, int, int]]:
        """Return ``(date, check_in_count, distinct_people)`` for each day."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT substr(timestamp, 1, 10) AS d, "
                "SUM(action = 'IN') AS ins, COUNT(DISTINCT user_code) AS people "
                "FROM attendance WHERE timestamp >= ? AND timestamp <= ? "
                "GROUP BY d ORDER BY d",
                (f"{date_from} 00:00:00", f"{date_to} 23:59:59")).fetchall()
        return [(r["d"], int(r["ins"] or 0), int(r["people"])) for r in rows]

    # ------------------------------------------------------------------ #
    # failed attempts
    # ------------------------------------------------------------------ #
    def log_failure(self, reason: str, user_code: Optional[str] = None,
                    detail: str = "") -> None:
        """Persist a rejected check-in attempt."""
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO failed_logs (user_code, reason, detail, timestamp) "
                "VALUES (?, ?, ?, ?)", (user_code, reason, detail[:200], _now()))

    def query_failures(self, date_from: Optional[str] = None,
                       date_to: Optional[str] = None) -> list[sqlite3.Row]:
        sql = "SELECT id, user_code, reason, detail, timestamp FROM failed_logs WHERE 1=1"
        params: list = []
        if date_from:
            sql += " AND timestamp >= ?"
            params.append(f"{date_from} 00:00:00")
        if date_to:
            sql += " AND timestamp <= ?"
            params.append(f"{date_to} 23:59:59")
        sql += " ORDER BY id DESC"
        with self._connect() as conn:
            return conn.execute(sql, params).fetchall()

    def clear_failures(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM failed_logs")

    def count_failures_today(self) -> int:
        today = datetime.now().strftime("%Y-%m-%d")
        with self._connect() as conn:
            return int(conn.execute(
                "SELECT COUNT(*) AS n FROM failed_logs WHERE timestamp >= ?",
                (today + " 00:00:00",)).fetchone()["n"])

    def count_users(self) -> int:
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) AS n FROM users").fetchone()["n"])

    def count_checkins_today(self) -> int:
        today = datetime.now().strftime("%Y-%m-%d")
        with self._connect() as conn:
            return int(conn.execute(
                "SELECT COUNT(*) AS n FROM attendance WHERE action='IN' "
                "AND timestamp >= ?", (today + " 00:00:00",)).fetchone()["n"])

    # ------------------------------------------------------------------ #
    # admins
    # ------------------------------------------------------------------ #
    def verify_admin(self, username: str, password: str) -> bool:
        """Return True when the credentials are valid."""
        with self._connect() as conn:
            row = conn.execute("SELECT password_hash FROM admins WHERE username = ?",
                               (username.strip(),)).fetchone()
        if row is None:
            # Burn comparable time so unknown usernames are not distinguishable.
            verify_password(password, hash_password("dummy"))
            return False
        return verify_password(password, row["password_hash"])

    def change_admin_password(self, username: str, old: str, new: str) -> None:
        """Change an admin password after verifying the old one."""
        if len(new) < config.MIN_PASSWORD_LENGTH:
            raise ValidationError(
                f"ລະຫັດຜ່ານໃໝ່ຕ້ອງມີຢ່າງໜ້ອຍ {config.MIN_PASSWORD_LENGTH} ຕົວອັກສອນ")
        if not self.verify_admin(username, old):
            raise ValidationError("ລະຫັດຜ່ານເດີມບໍ່ຖືກຕ້ອງ")
        with self._connect() as conn:
            conn.execute("UPDATE admins SET password_hash = ? WHERE username = ?",
                         (hash_password(new), username.strip()))

    def admin_uses_default_password(self, username: str) -> bool:
        """True while the account still has the factory password."""
        return self.verify_admin(username, config.DEFAULT_ADMIN_PASSWORD)

    # ------------------------------------------------------------------ #
    # settings
    # ------------------------------------------------------------------ #
    def get_setting(self, key: str, default: str = "") -> str:
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM settings WHERE key = ?",
                               (key,)).fetchone()
        return row["value"] if row else default

    def set_setting(self, key: str, value: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO settings (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value))

    def get_bool(self, key: str, default: bool = False) -> bool:
        return self.get_setting(key, "1" if default else "0") == "1"

    def set_bool(self, key: str, value: bool) -> None:
        self.set_setting(key, "1" if value else "0")

