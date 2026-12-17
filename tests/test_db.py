"""Unit tests for db.py (run:  python -m unittest discover -s tests -v)."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
import db  # noqa: E402


def _enc(seed: int) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(128).astype(np.float32)


class DatabaseTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.database = db.Database(Path(self._tmp.name) / "test.db")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _make(self, name="ທ້າວ ສົມຊາຍ ໃຈດີ", phone="02055551234") -> db.User:
        return self.database.create_user(name, phone, [_enc(i) for i in range(5)], "sface")

    # -- validation ---------------------------------------------------------
    def test_phone_normalisation_and_validation(self) -> None:
        self.assertEqual(db.validate_phone("020-5555-1234"), "02055551234")
        self.assertEqual(db.validate_phone("+856 20 5555 1234"), "02055551234")
        self.assertEqual(db.validate_phone("081-234-5678"), "0812345678")
        self.assertEqual(db.validate_phone("+66 81 234 5678"), "0812345678")
        for bad in ("12345", "abcdefghij", "", "08123"):
            with self.assertRaises(db.ValidationError):
                db.validate_phone(bad)

    def test_name_validation(self) -> None:
        self.assertEqual(db.validate_name("  ສົມຊາຍ   ໃຈດີ "), "ສົມຊາຍ ໃຈດີ")
        for bad in ("", "a", "John123", "x" * 200):
            with self.assertRaises(db.ValidationError):
                db.validate_name(bad)

    # -- users ----------------------------------------------------------------
    def test_user_codes_are_sequential_and_unique(self) -> None:
        a = self._make(phone="02011111111")
        b = self._make(name="ນາງ ສົມຍິງ ຮັກຮຽນ", phone="02022222222")
        self.assertEqual(a.user_code, "USR-0001")
        self.assertEqual(b.user_code, "USR-0002")

    def test_duplicate_phone_rejected(self) -> None:
        self._make()
        with self.assertRaises(db.DuplicatePhoneError):
            self._make(name="ຄົນອື່ນ")
        self.assertTrue(self.database.phone_exists("020-5555-1234"))
        # a failed insert must not leave a half-created user behind
        self.assertEqual(self.database.count_users(), 1)

    def test_encodings_round_trip(self) -> None:
        user = self._make()
        stored = self.database.get_encodings(user.id)
        self.assertEqual(len(stored), 5)
        np.testing.assert_allclose(stored[0], _enc(0))

    def test_edit_user(self) -> None:
        u = self._make()
        other = self._make(name="ນາງ ສົມຍິງ ຮັກຮຽນ", phone="02099999999")
        self.database.update_user(u.id, "ສົມຊາຍ ແກ້ໄຂ", "02000000000")
        self.assertEqual(self.database.get_user(u.id).full_name, "ສົມຊາຍ ແກ້ໄຂ")
        with self.assertRaises(db.DuplicatePhoneError):
            self.database.update_user(other.id, "ສົມຍິງ", "02000000000")

    def test_delete_user_removes_face_data(self) -> None:
        u = self._make()
        self.database.delete_user(u.id)
        self.assertIsNone(self.database.get_user(u.id))
        self.assertEqual(self.database.count_encodings(u.id), 0)

    def test_delete_keeps_history_unless_purged(self) -> None:
        u = self._make()
        self.database.record_attendance(u)
        self.database.delete_user(u.id, purge_history=False)
        self.assertEqual(len(self.database.query_attendance()), 1)
        u2 = self._make(phone="0877777777")
        self.database.record_attendance(u2)
        self.database.log_failure("ໃບໜ້າບໍ່ກົງ", u2.user_code)
        self.database.delete_user(u2.id, purge_history=True)
        self.assertEqual(len(self.database.query_attendance(user_code=u2.user_code)), 0)
        self.assertEqual(len(self.database.query_failures()), 0)

    # -- attendance -------------------------------------------------------------
    def test_attendance_toggles_in_out(self) -> None:
        u = self._make()
        actions = [self.database.record_attendance(u).action for _ in range(3)]
        self.assertEqual(actions, ["IN", "OUT", "IN"])

    def test_attendance_filters(self) -> None:
        u = self._make()
        self.database.record_attendance(u)
        self.assertEqual(len(self.database.query_attendance(user_code=u.user_code)), 1)
        self.assertEqual(len(self.database.query_attendance("2000-01-01", "2000-01-02")), 0)
        days = self.database.attendance_per_day("2000-01-01", "2999-01-01")
        self.assertEqual(len(days), 1)
        self.assertEqual(days[0][1:], (1, 1))

    def test_failed_log(self) -> None:
        self.database.log_failure("QR ບໍ່ຖືກຕ້ອງ", None, "hello")
        rows = self.database.query_failures()
        self.assertEqual(rows[0]["reason"], "QR ບໍ່ຖືກຕ້ອງ")

    # -- admin / settings -----------------------------------------------------
    def test_admin_password(self) -> None:
        self.assertTrue(self.database.verify_admin(
            config.DEFAULT_ADMIN_USERNAME, config.DEFAULT_ADMIN_PASSWORD))
        self.assertFalse(self.database.verify_admin("admin", "wrong"))
        self.assertFalse(self.database.verify_admin("nobody", "x"))
        self.database.change_admin_password("admin", config.DEFAULT_ADMIN_PASSWORD, "newpass1")
        self.assertTrue(self.database.verify_admin("admin", "newpass1"))
        with self.assertRaises(db.ValidationError):
            self.database.change_admin_password("admin", "bad-old", "newpass2")
        with self.assertRaises(db.ValidationError):
            self.database.change_admin_password("admin", "newpass1", "123")

    def test_password_is_hashed_and_pbkdf2_fallback_works(self) -> None:
        h = db.hash_password("secret")
        self.assertNotIn("secret", h)
        saved, db.bcrypt = db.bcrypt, None
        try:
            h2 = db.hash_password("secret")
            self.assertTrue(h2.startswith("pbkdf2$"))
            self.assertTrue(db.verify_password("secret", h2))
            self.assertFalse(db.verify_password("other", h2))
        finally:
            db.bcrypt = saved

    def test_settings(self) -> None:
        self.assertFalse(self.database.get_bool("x"))
        self.database.set_bool("x", True)
        self.assertTrue(self.database.get_bool("x"))


if __name__ == "__main__":
    unittest.main()
