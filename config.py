"""Central configuration for the Face + QR Attendance System.

Every path, threshold and UI constant lives here so the other modules stay free
of magic numbers.  Nothing in this file has side effects except
:func:`ensure_directories`, which is called once at start-up.
"""
from __future__ import annotations

import sys
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
BASE_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = BASE_DIR / "data"
QR_DIR: Path = DATA_DIR / "qrcodes"
EXPORT_DIR: Path = DATA_DIR / "exports"
MODEL_DIR: Path = DATA_DIR / "models"
DB_PATH: Path = DATA_DIR / "app.db"
ASSETS_DIR: Path = BASE_DIR / "assets"
FONT_DIR: Path = ASSETS_DIR / "fonts"
BUNDLED_LAO_FONT: Path = FONT_DIR / "Phetsarath-Regular.ttf"

# --------------------------------------------------------------------------- #
# Application
# --------------------------------------------------------------------------- #
APP_TITLE: str = "ລະບົບເຊັກຊື່ດ້ວຍໃບໜ້າ + QR Code"
APP_SIZE: tuple[int, int] = (1100, 720)
APP_MIN_SIZE: tuple[int, int] = (980, 660)
APPEARANCE_MODE: str = "light"          # "light" | "dark" | "system"
COLOR_THEME: str = "blue"

IS_WINDOWS: bool = sys.platform.startswith("win")
IS_MACOS: bool = sys.platform == "darwin"

# Fonts that contain Lao glyphs, in order of preference, per platform.
# The first one that is actually installed is used (see ui_common.pick_font).
LAO_FONT_CANDIDATES: tuple[str, ...] = (
    ("Phetsarath OT", "Leelawadee UI", "DokChampa", "Saysettha OT",
     "Nirmala UI", "Segoe UI")
    if IS_WINDOWS
    else ("Lao Sangam MN", "Lao MN", "Phetsarath OT", "Noto Sans Lao",
          "Saysettha OT", "Tahoma")
)

# --------------------------------------------------------------------------- #
# Camera
# --------------------------------------------------------------------------- #
CAMERA_INDEX: int = 0
CAMERA_WIDTH: int = 640
CAMERA_HEIGHT: int = 480
PREVIEW_FPS_MS: int = 33                # UI refresh interval (~30 fps)

# --------------------------------------------------------------------------- #
# Registration
# --------------------------------------------------------------------------- #
FACE_SAMPLES_REQUIRED: int = 5
PHONE_PATTERN: str = r"^0\d{8,10}$"     # Lao (020XXXXXXXX / 030XXXXXXX) & 9-10 digit numbers
NAME_MIN_LENGTH: int = 2
NAME_MAX_LENGTH: int = 80

# --------------------------------------------------------------------------- #
# QR
# --------------------------------------------------------------------------- #
USER_CODE_PREFIX: str = "USR-"
USER_CODE_PATTERN: str = r"^USR-\d{4,}$"
QR_BOX_SIZE: int = 10
QR_BORDER: int = 4

# --------------------------------------------------------------------------- #
# Face recognition
# --------------------------------------------------------------------------- #
# "sface"     -> OpenCV YuNet + SFace deep embedding (default, accurate)
# "mediapipe" -> MediaPipe FaceLandmarker geometry embedding (lightweight demo)
FACE_BACKEND: str = "sface"

YUNET_MODEL: Path = MODEL_DIR / "face_detection_yunet_2023mar.onnx"
YUNET_URL: str = ("https://github.com/opencv/opencv_zoo/raw/main/models/"
                  "face_detection_yunet/face_detection_yunet_2023mar.onnx")
SFACE_MODEL: Path = MODEL_DIR / "face_recognition_sface_2021dec.onnx"
SFACE_URL: str = ("https://github.com/opencv/opencv_zoo/raw/main/models/"
                  "face_recognition_sface/face_recognition_sface_2021dec.onnx")
FACE_LANDMARKER_MODEL: Path = MODEL_DIR / "face_landmarker.task"
FACE_LANDMARKER_URL: str = ("https://storage.googleapis.com/mediapipe-models/"
                            "face_landmarker/face_landmarker/float16/1/"
                            "face_landmarker.task")

FACE_DETECT_SCORE: float = 0.85         # YuNet confidence threshold
FACE_MIN_SIZE_PX: int = 90              # reject faces smaller than this (too far)
# Cosine-similarity thresholds (higher = more similar).  0.363 is the value
# recommended by the OpenCV SFace authors; we use a slightly stricter default.
SFACE_MATCH_THRESHOLD: float = 0.40
MEDIAPIPE_MATCH_THRESHOLD: float = 0.985

# --------------------------------------------------------------------------- #
# Check-in
# --------------------------------------------------------------------------- #
FACE_TIMEOUT_SEC: float = 12.0          # time allowed for the face step (incl. blink)
FACE_CONFIRM_FRAMES: int = 2            # consecutive matching frames required
FACE_MAX_MISMATCH_FRAMES: int = 1       # reject immediately on first face mismatch
MIN_SECONDS_BETWEEN_SCANS: int = 30     # anti double-tap per user
RESULT_DISPLAY_SEC: float = 4.0         # how long a result banner stays up

# Liveness (blink) parameters
BLINKS_REQUIRED: int = 1

# --------------------------------------------------------------------------- #
# Admin
# --------------------------------------------------------------------------- #
DEFAULT_ADMIN_USERNAME: str = "admin"
DEFAULT_ADMIN_PASSWORD: str = "admin1234"
MIN_PASSWORD_LENGTH: int = 6
MAX_LOGIN_ATTEMPTS: int = 5
LOGIN_LOCKOUT_SEC: int = 30

# Settings keys stored in the `settings` table
SETTING_LIVENESS: str = "liveness_enabled"


def ensure_directories() -> None:
    """Create the on-disk folders the application writes to."""
    for folder in (DATA_DIR, QR_DIR, EXPORT_DIR, MODEL_DIR, FONT_DIR):
        folder.mkdir(parents=True, exist_ok=True)
