"""QR-code generation, decoding and PDF export.

* :class:`QRGenerator` - make ``data/qrcodes/USR-0001.png`` (``qrcode`` + Pillow).
* :class:`QRScanner`   - decode a QR from a webcam frame (OpenCV ``QRCodeDetector``).
* :func:`export_qr_pdf` - one-page A5 PDF with the QR and user details (``fpdf2``).
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import qrcode
from PIL import Image, ImageDraw, ImageFont
from qrcode.constants import ERROR_CORRECT_M

import config

log = logging.getLogger(__name__)


class QRError(Exception):
    """Raised for QR creation / export problems (message is Lao)."""


def is_valid_user_code(text: str) -> bool:
    """True when ``text`` looks like ``USR-0001``."""
    return bool(re.fullmatch(config.USER_CODE_PATTERN, (text or "").strip()))


# --------------------------------------------------------------------------- #
# Generation
# --------------------------------------------------------------------------- #
class QRGenerator:
    """Create personal QR code images."""

    def __init__(self, output_dir: Path = config.QR_DIR) -> None:
        self.output_dir = Path(output_dir)

    def path_for(self, user_code: str) -> Path:
        """Where the PNG of ``user_code`` is (or will be) stored."""
        return self.output_dir / f"{user_code}.png"

    def generate(self, user_code: str, caption: bool = True) -> Path:
        """Render the QR for ``user_code`` and save it as a PNG.

        Returns the file path.  The QR payload is *only* the user ID.
        """
        if not is_valid_user_code(user_code):
            raise QRError(f"ລະຫັດຜູ້ໃຊ້ບໍ່ຖືກຕ້ອງ: {user_code!r}")
        try:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            qr = qrcode.QRCode(error_correction=ERROR_CORRECT_M,
                               box_size=config.QR_BOX_SIZE, border=config.QR_BORDER)
            qr.add_data(user_code)
            qr.make(fit=True)
            img = qr.make_image(fill_color="black", back_color="white").convert("RGB")
            if caption:
                img = self._add_caption(img, user_code)
            path = self.path_for(user_code)
            img.save(path, format="PNG")
            return path
        except OSError as exc:
            raise QRError(f"ບໍ່ສາມາດບັນທຶກໄຟລ໌ QR ໄດ້: {exc}") from exc

    @staticmethod
    def _add_caption(img: Image.Image, text: str) -> Image.Image:
        """Append the user code under the QR (helps when a QR is printed)."""
        latin = _find_latin_font()
        try:
            font = ImageFont.truetype(str(latin), 34) if latin else ImageFont.load_default()
        except OSError:
            font = ImageFont.load_default()
        pad = 50
        canvas = Image.new("RGB", (img.width, img.height + pad), "white")
        canvas.paste(img, (0, 0))
        draw = ImageDraw.Draw(canvas)
        width = draw.textlength(text, font=font)
        draw.text(((img.width - width) / 2, img.height - 6), text,
                  fill="black", font=font)
        return canvas


# --------------------------------------------------------------------------- #
# Scanning
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class QRScanResult:
    """A decoded QR code and where it was seen in the frame."""

    text: str
    points: Optional[np.ndarray]   # shape (4, 2) float32 or None


class QRScanner:
    """Decode QR codes from BGR frames using OpenCV.

    One instance must only be used from one thread at a time (the underlying
    detector is stateful).  The check-in screen keeps it on its worker thread.
    """

    def __init__(self) -> None:
        self._detector = cv2.QRCodeDetector()

    def scan(self, frame_bgr: np.ndarray) -> Optional[QRScanResult]:
        """Return the first QR found in the frame, or ``None``.

        Never raises on malformed frames - an unreadable image is simply
        "no QR".
        """
        if frame_bgr is None or frame_bgr.size == 0:
            return None
        for candidate in self._candidates(frame_bgr):
            try:
                text, points, _ = self._detector.detectAndDecode(candidate)
            except cv2.error as exc:  # pragma: no cover - OpenCV internal
                log.debug("QR decode error: %s", exc)
                continue
            if text:
                pts = None if points is None else np.asarray(points).reshape(-1, 2)
                if pts is not None and candidate.shape != frame_bgr.shape:
                    scale = frame_bgr.shape[1] / candidate.shape[1]
                    pts = pts * scale
                return QRScanResult(text.strip(), pts)
        return None

    @staticmethod
    def _candidates(frame: np.ndarray):
        """Yield the frame, then a contrast-enhanced version as a fallback."""
        yield frame
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        yield cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)


# --------------------------------------------------------------------------- #
# PDF export
# --------------------------------------------------------------------------- #
def _find_latin_font() -> Optional[Path]:
    """Return a TTF with Latin/ASCII glyphs (matplotlib's DejaVuSans or system)."""
    candidates: list[Path] = []
    try:
        import matplotlib
        candidates.append(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf")
    except Exception:
        pass
    candidates.extend([
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/segoeui.ttf"),
        Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
        Path("/Library/Fonts/Arial.ttf"),
    ])
    return next((p for p in candidates if p.exists()), None)


def _find_lao_font() -> Optional[Path]:
    """Return a TTF with Lao glyphs: bundled first, then common system paths."""
    candidates = [
        config.BUNDLED_LAO_FONT,
        Path("C:/Windows/Fonts/LeelawUI.ttf"),
        Path("C:/Windows/Fonts/dokchamp.ttf"),
        Path("C:/Windows/Fonts/laoui.ttf"),
        Path("/System/Library/Fonts/Supplemental/Lao Sangam MN.ttf"),
        Path("/System/Library/Fonts/Supplemental/Lao MN.ttc"),
    ]
    return next((p for p in candidates if p.exists()), None)


def export_qr_pdf(user_code: str, full_name: str, phone: str,
                  qr_png: Path, out_path: Path) -> Path:
    """Write a printable A5 PDF card containing the QR and user details."""
    try:
        from fpdf import FPDF
    except ImportError as exc:  # pragma: no cover
        raise QRError("ບໍ່ພົບໄລບຣາຣີ fpdf2 (pip install fpdf2)") from exc

    qr_png = Path(qr_png)
    if not qr_png.exists():
        raise QRError("ບໍ່ພົບໄຟລ໌ QR Code")
    font_path = _find_lao_font()
    try:
        pdf = FPDF(orientation="P", unit="mm", format=(148, 210))   # A5
        pdf.set_auto_page_break(False)
        pdf.add_page()
        if font_path is not None:
            pdf.add_font("Lao", "", str(font_path))
            latin_path = _find_latin_font()
            if latin_path is not None:
                pdf.add_font("Latin", "", str(latin_path))
                pdf.set_fallback_fonts(["Latin"])
            try:  # proper stacking of Lao vowels/tone marks (needs uharfbuzz)
                pdf.set_text_shaping(True)
            except Exception:
                pass
            family = "Lao"
            title, name_l, phone_l, note = (
                "ບັດ QR Code ສຳລັບເຊັກຊື່", "ຊື່", "ເບີໂທ",
                "ກະລຸນາເກັບຮັກສາ ແລະ ບໍ່ແຊຣ໌ QR ນີ້ໃຫ້ຜູ້ອື່ນ")
        else:  # no Lao font available: ASCII-only card
            pdf.set_font("Helvetica", "", 16)
            family = "Helvetica"
            title, name_l, phone_l, note = (
                "Attendance QR Card", "Name", "Phone", "Keep this card private.")
            full_name = full_name.encode("ascii", "replace").decode()

        pdf.set_font(family, "", 22)
        pdf.cell(0, 14, title, align="C", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(4)
        side = 90
        pdf.image(str(qr_png), x=(pdf.w - side) / 2, y=pdf.get_y(), w=side)
        pdf.set_y(pdf.get_y() + side + 12)
        pdf.set_font(family, "", 18)
        pdf.cell(0, 10, f"{name_l}: {full_name}", align="C",
                 new_x="LMARGIN", new_y="NEXT")
        pdf.cell(0, 10, f"ID: {user_code}", align="C",
                 new_x="LMARGIN", new_y="NEXT")
        pdf.cell(0, 10, f"{phone_l}: {phone}", align="C",
                 new_x="LMARGIN", new_y="NEXT")
        pdf.ln(6)
        pdf.set_font(family, "", 12)
        pdf.cell(0, 8, note, align="C", new_x="LMARGIN", new_y="NEXT")
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pdf.output(str(out_path))
        return out_path
    except (OSError, RuntimeError, ValueError) as exc:
        raise QRError(f"ສ້າງໄຟລ໌ PDF ບໍ່ສຳເລັດ: {exc}") from exc
