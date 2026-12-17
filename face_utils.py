"""Face detection / embedding / comparison behind a small swappable interface.

Public API (what the rest of the app uses)::

    encode_face(image_bgr)              -> np.ndarray   # one embedding, raises FaceError
    compare_faces(known, candidate)     -> MatchResult  # best cosine similarity
    detect_faces(image_bgr)             -> list[FaceBox]
    BlinkDetector                       # optional liveness (MediaPipe)

Backends (select with ``config.FACE_BACKEND``):

``sface``      OpenCV YuNet detector + SFace CNN embedding (128-D).  Default.
               Pure ``opencv-python`` wheels + two small ONNX files: no dlib, no
               CMake, no TensorFlow/PyTorch.
``mediapipe``  MediaPipe FaceLandmarker (478 landmarks) -> normalised facial
               geometry vector.  Very light but far less discriminative; meant
               as a demo of how to plug a different backend in.

To add another backend (DeepFace, insightface, ...) subclass
:class:`FaceBackend`, implement ``encode`` / ``detect`` / ``similarity`` and
register it in :data:`BACKENDS`.
"""
from __future__ import annotations

import logging
import threading
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np

import config

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Errors / value objects
# --------------------------------------------------------------------------- #
class FaceError(Exception):
    """Base class for face problems.  ``str(exc)`` is a Lao user message."""


class NoFaceError(FaceError):
    """No face was found in the image."""


class MultipleFacesError(FaceError):
    """More than one face was found in the image."""


class FaceTooSmallError(FaceError):
    """The face is too far from the camera."""


class FaceModelError(FaceError):
    """A model file is missing / cannot be loaded or downloaded."""


@dataclass(frozen=True)
class FaceBox:
    """Face bounding box in pixel coordinates of the analysed image."""

    x: int
    y: int
    w: int
    h: int
    score: float = 1.0


@dataclass(frozen=True)
class MatchResult:
    """Result of comparing a candidate face with stored embeddings."""

    matched: bool
    score: float        # best cosine similarity (-1 .. 1), -1 when nothing to compare
    threshold: float


# --------------------------------------------------------------------------- #
# Model download helper
# --------------------------------------------------------------------------- #
def ensure_model(path: Path, url: str, timeout: int = 60) -> Path:
    """Make sure ``path`` exists, downloading ``url`` on first use."""
    path = Path(path)
    if path.exists() and path.stat().st_size > 1024:
        return path
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        log.info("Downloading %s ...", url)
        with urllib.request.urlopen(url, timeout=timeout) as resp, open(tmp, "wb") as out:
            while chunk := resp.read(1 << 16):
                out.write(chunk)
        tmp.replace(path)
        return path
    except Exception as exc:
        raise FaceModelError(
            f"ບໍ່ພົບໄຟລ໌ໂມເດລ {path.name} ແລະ ດາວໂຫຼດບໍ່ສຳເລັດ "
            f"(ກວດສອບອິນເຕີເນັດ ຫຼື ຣັນ: python face_utils.py --download)") from exc


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity of two 1-D vectors (0.0 for degenerate input)."""
    a = np.asarray(a, dtype=np.float32).ravel()
    b = np.asarray(b, dtype=np.float32).ravel()
    if a.shape != b.shape:
        return -1.0
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom > 1e-9 else 0.0


# --------------------------------------------------------------------------- #
# Backend interface
# --------------------------------------------------------------------------- #
class FaceBackend(ABC):
    """Interface every face-recognition backend implements."""

    name: str = "base"
    threshold: float = 0.5

    @abstractmethod
    def detect(self, image_bgr: np.ndarray) -> list[FaceBox]:
        """Return every face found in ``image_bgr`` (may be empty)."""

    @abstractmethod
    def encode(self, image_bgr: np.ndarray) -> tuple[np.ndarray, FaceBox]:
        """Embed the single face in the image.

        Raises :class:`NoFaceError`, :class:`MultipleFacesError`,
        :class:`FaceTooSmallError` or :class:`FaceModelError`.
        """

    def similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """Similarity between two embeddings (higher = more alike)."""
        return cosine_similarity(a, b)


# --------------------------------------------------------------------------- #
# Backend 1: OpenCV YuNet + SFace
# --------------------------------------------------------------------------- #
class SFaceBackend(FaceBackend):
    """YuNet face detector + SFace recognition network, both via OpenCV DNN."""

    name = "sface"

    def __init__(self) -> None:
        self.threshold = config.SFACE_MATCH_THRESHOLD
        self._lock = threading.Lock()      # cv2.dnn objects are not thread-safe
        self._detector: Optional[cv2.FaceDetectorYN] = None
        self._recognizer: Optional[cv2.FaceRecognizerSF] = None

    def _load(self) -> None:
        if self._detector is not None and self._recognizer is not None:
            return
        det = ensure_model(config.YUNET_MODEL, config.YUNET_URL)
        rec = ensure_model(config.SFACE_MODEL, config.SFACE_URL)
        try:
            self._detector = cv2.FaceDetectorYN.create(
                str(det), "", (320, 320), config.FACE_DETECT_SCORE, 0.3, 5000)
            self._recognizer = cv2.FaceRecognizerSF.create(str(rec), "")
        except (cv2.error, AttributeError) as exc:
            raise FaceModelError(f"ໂຫຼດໂມເດລໃບໜ້າບໍ່ສຳເລັດ: {exc}") from exc

    def _detect_raw(self, image_bgr: np.ndarray) -> np.ndarray:
        self._load()
        h, w = image_bgr.shape[:2]
        assert self._detector is not None
        self._detector.setInputSize((w, h))
        _, faces = self._detector.detect(image_bgr)
        return faces if faces is not None else np.empty((0, 15), np.float32)

    @staticmethod
    def _box(row: np.ndarray) -> FaceBox:
        return FaceBox(int(row[0]), int(row[1]), int(row[2]), int(row[3]), float(row[-1]))

    def detect(self, image_bgr: np.ndarray) -> list[FaceBox]:
        with self._lock:
            return [self._box(r) for r in self._detect_raw(image_bgr)]

    def encode(self, image_bgr: np.ndarray) -> tuple[np.ndarray, FaceBox]:
        with self._lock:
            faces = self._detect_raw(image_bgr)
            if len(faces) == 0:
                raise NoFaceError("ບໍ່ພົບໃບໜ້າ ກະລຸນາເບິ່ງກົງໃສ່ກ້ອງ")
            if len(faces) > 1:
                raise MultipleFacesError("ພົບໃບໜ້າຫຼາຍກວ່າ 1 ຄົນ ກະລຸນາໃຫ້ເຫຼືອພຽງຄົນດຽວ")
            row = faces[0]
            box = self._box(row)
            if min(box.w, box.h) < config.FACE_MIN_SIZE_PX:
                raise FaceTooSmallError("ໃບໜ້າຢູ່ໄກເກີນໄປ ກະລຸນາເຂົ້າໃກ້ກ້ອງ")
            assert self._recognizer is not None
            try:
                aligned = self._recognizer.alignCrop(image_bgr, row)
                feature = self._recognizer.feature(aligned)
            except cv2.error as exc:
                raise FaceError(f"ປະມວນຜົນໃບໜ້າບໍ່ສຳເລັດ: {exc}") from exc
        vec = np.asarray(feature, dtype=np.float32).ravel()
        vec = vec / (np.linalg.norm(vec) + 1e-9)       # store L2-normalised
        return vec, box


# --------------------------------------------------------------------------- #
# MediaPipe helpers (landmarks) - shared by the geometry backend & liveness
# --------------------------------------------------------------------------- #
class _LandmarkerHolder:
    """Lazily creates one MediaPipe FaceLandmarker per thread-safe use."""

    def __init__(self, num_faces: int) -> None:
        self._num_faces = num_faces
        self._landmarker = None
        self._lock = threading.Lock()

    def detect(self, image_bgr: np.ndarray) -> list[np.ndarray]:
        """Return a list of (N, 3) float32 landmark arrays (normalised coords)."""
        with self._lock:
            if self._landmarker is None:
                self._landmarker = self._create()
            import mediapipe as mp
            rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB,
                             data=np.ascontiguousarray(rgb))
            result = self._landmarker.detect(image)
        return [np.array([[p.x, p.y, p.z] for p in face], dtype=np.float32)
                for face in result.face_landmarks]

    def _create(self):
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision
        except ImportError as exc:
            raise FaceModelError("ບໍ່ພົບໄລບຣາຣີ mediapipe (pip install mediapipe)") from exc
        model = ensure_model(config.FACE_LANDMARKER_MODEL, config.FACE_LANDMARKER_URL)
        try:
            options = vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(model)),
                running_mode=vision.RunningMode.IMAGE,
                num_faces=self._num_faces,
                min_face_detection_confidence=0.5,
                min_face_presence_confidence=0.5)
            return vision.FaceLandmarker.create_from_options(options)
        except Exception as exc:
            raise FaceModelError(f"ໂຫຼດໂມເດລ MediaPipe ບໍ່ສຳເລັດ: {exc}") from exc


# Landmark indices (MediaPipe FaceMesh topology)
_LEFT_EYE = (33, 160, 158, 133, 153, 144)      # p1..p6 for the EAR formula
_RIGHT_EYE = (362, 385, 387, 263, 373, 380)
_EYE_OUTER_L, _EYE_OUTER_R = 33, 263
_GEOMETRY_POINTS = (
    1, 4, 6, 10, 152, 234, 454, 33, 133, 362, 263, 61, 291, 0, 17, 13, 14,
    70, 63, 105, 66, 107, 336, 296, 334, 293, 300, 168, 197, 195, 5, 2, 98,
    327, 205, 425, 50, 280, 172, 397, 58, 288, 132, 361, 93, 323, 127, 356)


# --------------------------------------------------------------------------- #
# Backend 2: MediaPipe landmark geometry (lightweight, experimental)
# --------------------------------------------------------------------------- #
class MediaPipeBackend(FaceBackend):
    """Embedding = pose-normalised distances between stable facial landmarks."""

    name = "mediapipe"

    def __init__(self) -> None:
        self.threshold = config.MEDIAPIPE_MATCH_THRESHOLD
        self._landmarker = _LandmarkerHolder(num_faces=2)

    def _faces(self, image_bgr: np.ndarray) -> list[np.ndarray]:
        return self._landmarker.detect(image_bgr)

    @staticmethod
    def _box(lm: np.ndarray, shape: tuple[int, ...]) -> FaceBox:
        h, w = shape[:2]
        x0, y0 = lm[:, 0].min() * w, lm[:, 1].min() * h
        x1, y1 = lm[:, 0].max() * w, lm[:, 1].max() * h
        return FaceBox(int(x0), int(y0), int(x1 - x0), int(y1 - y0))

    def detect(self, image_bgr: np.ndarray) -> list[FaceBox]:
        return [self._box(lm, image_bgr.shape) for lm in self._faces(image_bgr)]

    def encode(self, image_bgr: np.ndarray) -> tuple[np.ndarray, FaceBox]:
        faces = self._faces(image_bgr)
        if not faces:
            raise NoFaceError("ບໍ່ພົບໃບໜ້າ ກະລຸນາເບິ່ງກົງໃສ່ກ້ອງ")
        if len(faces) > 1:
            raise MultipleFacesError("ພົບໃບໜ້າຫຼາຍກວ່າ 1 ຄົນ ກະລຸນາໃຫ້ເຫຼືອພຽງຄົນດຽວ")
        lm = faces[0]
        box = self._box(lm, image_bgr.shape)
        if min(box.w, box.h) < config.FACE_MIN_SIZE_PX:
            raise FaceTooSmallError("ໃບໜ້າຢູ່ໄກເກີນໄປ ກະລຸນາເຂົ້າໃກ້ກ້ອງ")
        return self._geometry_vector(lm, image_bgr.shape), box

    @staticmethod
    def _geometry_vector(lm: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
        """Align (translate/rotate/scale) landmarks, then flatten + centre."""
        h, w = shape[:2]
        pts = lm[list(_GEOMETRY_POINTS)].copy()
        pts[:, 0] *= w
        pts[:, 1] *= h
        pts[:, 2] *= w
        eye_l, eye_r = lm[_EYE_OUTER_L] * [w, h, w], lm[_EYE_OUTER_R] * [w, h, w]
        centre = (eye_l + eye_r) / 2
        angle = np.arctan2(eye_r[1] - eye_l[1], eye_r[0] - eye_l[0])
        rot = np.array([[np.cos(-angle), -np.sin(-angle)],
                        [np.sin(-angle), np.cos(-angle)]], dtype=np.float32)
        pts -= centre
        pts[:, :2] = pts[:, :2] @ rot.T
        pts /= max(float(np.linalg.norm(eye_r - eye_l)), 1e-6)
        vec = pts[:, :2].ravel()             # drop noisy z
        vec = vec - vec.mean()
        return (vec / (np.linalg.norm(vec) + 1e-9)).astype(np.float32)


BACKENDS: dict[str, type[FaceBackend]] = {
    SFaceBackend.name: SFaceBackend,
    MediaPipeBackend.name: MediaPipeBackend,
}

_backend: Optional[FaceBackend] = None
_backend_lock = threading.Lock()


def get_backend() -> FaceBackend:
    """Return the process-wide backend selected in :mod:`config`."""
    global _backend
    with _backend_lock:
        if _backend is None:
            try:
                _backend = BACKENDS[config.FACE_BACKEND]()
            except KeyError as exc:
                raise FaceModelError(
                    f"ບໍ່ຮູ້ຈັກ FACE_BACKEND '{config.FACE_BACKEND}'") from exc
        return _backend


def set_backend(backend: FaceBackend) -> None:
    """Swap the backend at run time (used by tests)."""
    global _backend
    with _backend_lock:
        _backend = backend


# --------------------------------------------------------------------------- #
# Public functional API
# --------------------------------------------------------------------------- #
def detect_faces(image_bgr: np.ndarray) -> list[FaceBox]:
    """Find all faces in a BGR image (never raises on an empty result)."""
    if image_bgr is None or image_bgr.size == 0:
        return []
    return get_backend().detect(image_bgr)


def encode_face_with_box(image_bgr: np.ndarray) -> tuple[np.ndarray, FaceBox]:
    """Like :func:`encode_face` but also returns the face box for overlays."""
    if image_bgr is None or image_bgr.size == 0:
        raise NoFaceError("ບໍ່ໄດ້ຮັບພາບຈາກກ້ອງ")
    return get_backend().encode(image_bgr)


def encode_face(image_bgr: np.ndarray) -> np.ndarray:
    """Return the embedding (float32 vector) of the single face in the image.

    Raises:
        NoFaceError, MultipleFacesError, FaceTooSmallError, FaceModelError.
    """
    return encode_face_with_box(image_bgr)[0]


def compare_faces(known_encodings: Sequence[np.ndarray], candidate: np.ndarray,
                  threshold: Optional[float] = None) -> MatchResult:
    """Compare ``candidate`` with a user's stored embeddings.

    The score is the *best* cosine similarity over the stored samples; the face
    matches when it reaches the backend threshold.
    """
    backend = get_backend()
    thr = backend.threshold if threshold is None else threshold
    if not known_encodings:
        return MatchResult(False, -1.0, thr)
    best = max(backend.similarity(k, candidate) for k in known_encodings)
    return MatchResult(best >= thr, best, thr)


def current_backend_name() -> str:
    """Name stored next to each embedding in the database."""
    return get_backend().name


# --------------------------------------------------------------------------- #
# Liveness: blink detection
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class LivenessState:
    """Snapshot of the blink detector after one frame."""

    face_found: bool
    ear: float
    blinks: int
    live: bool          # True once the required number of blinks was seen


class BlinkDetector:
    """Counts blinks from the eye-aspect-ratio (EAR) of MediaPipe landmarks.

    A blink = EAR falls well below the user's own open-eye baseline and then
    recovers.  It defeats a *static photo*, not a replayed video - see README.
    """

    CLOSED_RATIO = 0.72      # closed when EAR < baseline * ratio
    OPEN_RATIO = 0.85        # re-opened when EAR > baseline * ratio

    def __init__(self, blinks_required: int = config.BLINKS_REQUIRED) -> None:
        self._holder = _LandmarkerHolder(num_faces=1)
        self.blinks_required = blinks_required
        self.reset()

    def reset(self) -> None:
        """Forget previous frames (call before every new check-in)."""
        self._baseline: Optional[float] = None
        self._closed = False
        self.blinks = 0

    @staticmethod
    def eye_aspect_ratio(lm: np.ndarray, idx: tuple[int, ...]) -> float:
        p = lm[list(idx)][:, :2]
        vertical = np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])
        horizontal = 2.0 * np.linalg.norm(p[0] - p[3])
        return float(vertical / horizontal) if horizontal > 1e-9 else 0.0

    def update(self, image_bgr: np.ndarray) -> LivenessState:
        """Feed one frame; returns the cumulative state."""
        faces = self._holder.detect(image_bgr)
        if not faces:
            return LivenessState(False, 0.0, self.blinks, self.is_live)
        h, w = image_bgr.shape[:2]
        lm = faces[0] * np.array([w, h, w], dtype=np.float32)
        ear = (self.eye_aspect_ratio(lm, _LEFT_EYE)
               + self.eye_aspect_ratio(lm, _RIGHT_EYE)) / 2.0
        self._step(ear)
        return LivenessState(True, ear, self.blinks, self.is_live)

    def _step(self, ear: float) -> None:
        """State machine over EAR values (separated for unit testing)."""
        if self._baseline is None:
            self._baseline = ear
        if not self._closed:
            # slowly track the open-eye level, ignoring closed frames
            if ear >= self._baseline * self.CLOSED_RATIO:
                self._baseline = 0.9 * self._baseline + 0.1 * ear
            if ear < self._baseline * self.CLOSED_RATIO:
                self._closed = True
        elif ear > self._baseline * self.OPEN_RATIO:
            self._closed = False
            self.blinks += 1

    @property
    def is_live(self) -> bool:
        return self.blinks >= self.blinks_required


# --------------------------------------------------------------------------- #
# CLI helper:  python face_utils.py --download
# --------------------------------------------------------------------------- #
if __name__ == "__main__":  # pragma: no cover
    import sys

    logging.basicConfig(level=logging.INFO)
    if "--download" in sys.argv:
        config.ensure_directories()
        for p, u in ((config.YUNET_MODEL, config.YUNET_URL),
                     (config.SFACE_MODEL, config.SFACE_URL),
                     (config.FACE_LANDMARKER_MODEL, config.FACE_LANDMARKER_URL)):
            print("OK" if ensure_model(p, u) else "FAIL", p)
    else:
        print("usage: python face_utils.py --download")
