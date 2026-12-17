"""Unit tests for qr_utils.py."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import qr_utils  # noqa: E402


class QRTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.gen = qr_utils.QRGenerator(self.dir)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_code_validation(self) -> None:
        self.assertTrue(qr_utils.is_valid_user_code("USR-0001"))
        self.assertTrue(qr_utils.is_valid_user_code("USR-12345"))
        for bad in ("", "USR-1", "usr-0001", "HELLO", "USR-0001; DROP TABLE users"):
            self.assertFalse(qr_utils.is_valid_user_code(bad))

    def test_generate_and_scan_round_trip(self) -> None:
        path = self.gen.generate("USR-0042")
        self.assertTrue(path.exists())
        img = cv2.imread(str(path))
        self.assertIsNotNone(img)
        result = qr_utils.QRScanner().scan(img)
        self.assertIsNotNone(result)
        self.assertEqual(result.text, "USR-0042")

    def test_scan_survives_scaled_down_and_padded_frame(self) -> None:
        img = cv2.imread(str(self.gen.generate("USR-0007")))
        small = cv2.resize(img, (260, 290))
        frame = np.full((480, 640, 3), 90, np.uint8)
        frame[100:100 + small.shape[0], 200:200 + small.shape[1]] = small
        result = qr_utils.QRScanner().scan(frame)
        self.assertIsNotNone(result)
        self.assertEqual(result.text, "USR-0007")
        self.assertEqual(result.points.shape, (4, 2))

    def test_scan_blank_or_invalid_frames_return_none(self) -> None:
        scanner = qr_utils.QRScanner()
        self.assertIsNone(scanner.scan(np.zeros((480, 640, 3), np.uint8)))
        self.assertIsNone(scanner.scan(np.zeros((0, 0, 3), np.uint8)))
        self.assertIsNone(scanner.scan(None))

    def test_generate_rejects_bad_code(self) -> None:
        with self.assertRaises(qr_utils.QRError):
            self.gen.generate("not-a-code")

    def test_pdf_export(self) -> None:
        png = self.gen.generate("USR-0001")
        pdf = qr_utils.export_qr_pdf("USR-0001", "ທ້າວ ສົມຊາຍ ໃຈດີ", "02055551234",
                                     png, self.dir / "card.pdf")
        self.assertTrue(pdf.exists())
        self.assertEqual(pdf.read_bytes()[:5], b"%PDF-")
        self.assertGreater(pdf.stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
