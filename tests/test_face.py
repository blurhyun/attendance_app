"""Unit tests for face_utils.py.

Uses one public-domain NASA portrait (tests/fixtures/astronaut.jpg).  To also test
"different person is rejected" put another portrait at tests/fixtures/other.jpg
(optional, not shipped).
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
import face_utils  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures"


def _load(name: str, scale: float = 1.0):
    img = cv2.imread(str(FIXTURES / name))
    if img is None:
        return None
    return cv2.resize(img, None, fx=scale, fy=scale) if scale != 1.0 else img


def _augment(img: np.ndarray) -> dict[str, np.ndarray]:
    h, w = img.shape[:2]
    rot = lambda a: cv2.warpAffine(  # noqa: E731
        img, cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0), (w, h))
    noise = np.random.default_rng(0).normal(0, 12, img.shape)
    return {
        "dark": cv2.convertScaleAbs(img, alpha=0.6, beta=-10),
        "bright": cv2.convertScaleAbs(img, alpha=1.2, beta=30),
        "rot+8": rot(8), "rot-10": rot(-10),
        "blur": cv2.GaussianBlur(img, (7, 7), 0),
        "noise": np.clip(img + noise, 0, 255).astype(np.uint8),
    }


class SFaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        face_utils.set_backend(face_utils.SFaceBackend())
        cls.person = _load("astronaut.jpg", 2.0)      # face ~180 px, like a webcam
        if cls.person is None:
            raise unittest.SkipTest("fixture missing")
        cls.ref = face_utils.encode_face(cls.person)

    def test_embedding_shape_and_norm(self) -> None:
        self.assertEqual(self.ref.shape, (128,))
        self.assertEqual(self.ref.dtype, np.float32)
        self.assertAlmostEqual(float(np.linalg.norm(self.ref)), 1.0, places=3)

    def test_same_person_matches_under_variations(self) -> None:
        for name, img in _augment(self.person).items():
            with self.subTest(variation=name):
                res = face_utils.compare_faces([self.ref], face_utils.encode_face(img))
                self.assertTrue(res.matched, f"{name}: score={res.score:.3f}")

    def test_different_person_is_rejected(self) -> None:
        other = _load("other.jpg")
        if other is None:
            self.skipTest("optional tests/fixtures/other.jpg not present")
        res = face_utils.compare_faces([self.ref], face_utils.encode_face(other))
        self.assertFalse(res.matched, f"score={res.score:.3f}")

    def test_random_embedding_is_rejected(self) -> None:
        rnd = np.random.default_rng(1).standard_normal(128).astype(np.float32)
        self.assertFalse(face_utils.compare_faces([self.ref], rnd).matched)

    def test_no_known_encodings(self) -> None:
        res = face_utils.compare_faces([], self.ref)
        self.assertFalse(res.matched)

    def test_no_face(self) -> None:
        with self.assertRaises(face_utils.NoFaceError):
            face_utils.encode_face(np.full((480, 640, 3), 127, np.uint8))

    def test_empty_frame(self) -> None:
        with self.assertRaises(face_utils.NoFaceError):
            face_utils.encode_face(np.zeros((0, 0, 3), np.uint8))
        self.assertEqual(face_utils.detect_faces(None), [])

    def test_multiple_faces(self) -> None:
        two = np.hstack([self.person, self.person])
        with self.assertRaises(face_utils.MultipleFacesError):
            face_utils.encode_face(two)

    def test_face_too_small(self) -> None:
        canvas = np.full((480, 640, 3), 127, np.uint8)
        small = cv2.resize(self.person, None, fx=0.45, fy=0.45)     # face ~ 80 px
        canvas[:small.shape[0], :small.shape[1]] = small
        with self.assertRaises((face_utils.FaceTooSmallError, face_utils.NoFaceError)):
            face_utils.encode_face(canvas)


class InterfaceTests(unittest.TestCase):
    """The backend must be swappable behind encode_face / compare_faces."""

    def test_custom_backend_can_be_plugged_in(self) -> None:
        class Dummy(face_utils.FaceBackend):
            name, threshold = "dummy", 0.9

            def detect(self, image_bgr):
                return [face_utils.FaceBox(0, 0, 10, 10)]

            def encode(self, image_bgr):
                return np.array([1, 0, 0], np.float32), face_utils.FaceBox(0, 0, 10, 10)

        face_utils.set_backend(Dummy())
        try:
            enc = face_utils.encode_face(np.zeros((10, 10, 3), np.uint8))
            self.assertTrue(face_utils.compare_faces([enc], enc).matched)
            self.assertFalse(face_utils.compare_faces(
                [np.array([0, 1, 0], np.float32)], enc).matched)
            self.assertEqual(face_utils.current_backend_name(), "dummy")
        finally:
            face_utils.set_backend(face_utils.SFaceBackend())


class BlinkLogicTests(unittest.TestCase):
    """The blink state machine on synthetic eye-aspect-ratio sequences."""

    def _run(self, ears: list[float]) -> int:
        det = face_utils.BlinkDetector.__new__(face_utils.BlinkDetector)
        det.blinks_required = 1
        det.reset()
        for e in ears:
            det._step(e)
        return det.blinks

    def test_one_blink(self) -> None:
        self.assertEqual(self._run([0.30] * 10 + [0.12, 0.10, 0.15] + [0.30] * 5), 1)

    def test_two_blinks(self) -> None:
        seq = [0.30] * 8 + [0.1] * 2 + [0.3] * 8 + [0.1] * 2 + [0.3] * 3
        self.assertEqual(self._run(seq), 2)

    def test_open_eyes_never_blink(self) -> None:
        self.assertEqual(self._run([0.30, 0.29, 0.31, 0.30, 0.28] * 6), 0)

    def test_eyes_closed_without_reopening_is_not_a_blink(self) -> None:
        self.assertEqual(self._run([0.30] * 8 + [0.1] * 10), 0)

    def test_small_eyes_baseline_adapts(self) -> None:
        self.assertEqual(self._run([0.20] * 10 + [0.08] * 2 + [0.20] * 4), 1)


@unittest.skipUnless(config.FACE_LANDMARKER_MODEL.exists(),
                     "face_landmarker.task not downloaded")
class MediaPipeTests(unittest.TestCase):
    """Smoke tests for the MediaPipe geometry backend and the blink detector."""

    def test_geometry_backend_matches_same_image(self) -> None:
        img = _load("astronaut.jpg", 2.0)
        be = face_utils.MediaPipeBackend()
        a, _ = be.encode(img)
        b, _ = be.encode(_augment(img)["dark"])
        self.assertGreater(be.similarity(a, b), be.threshold)

    def test_blink_detector_runs_on_real_face(self) -> None:
        det = face_utils.BlinkDetector()
        state = det.update(_load("astronaut.jpg", 2.0))
        self.assertTrue(state.face_found)
        self.assertGreater(state.ear, 0.1)
        self.assertEqual(state.blinks, 0)
        self.assertFalse(det.update(np.zeros((240, 320, 3), np.uint8)).face_found)


if __name__ == "__main__":
    unittest.main()
