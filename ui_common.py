"""Shared UI building blocks: fonts, colours, status label, camera preview.

Kept separate from the screens so ``register.py`` / ``checkin.py`` / ``admin.py``
only contain screen logic.
"""
from __future__ import annotations

import logging
import shutil
import tkinter as tk
import tkinter.font as tkfont
from concurrent.futures import Future
from pathlib import Path
from tkinter import filedialog
from typing import Callable, Optional

import cv2
import numpy as np
from PIL import Image, ImageTk

import config
import qr_utils
from camera import CameraError, CameraStream

try:
    import customtkinter as ctk
except ImportError:  # pragma: no cover - requirements.txt installs it
    raise SystemExit("ຕ້ອງຕິດຕັ້ງ customtkinter ກ່ອນ: pip install -r requirements.txt")

log = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Colours
# --------------------------------------------------------------------------- #
COLOR_PRIMARY = "#1f6aa5"
COLOR_SUCCESS = "#1e8e3e"
COLOR_ERROR = "#d93025"
COLOR_WARN = "#e37400"
COLOR_INFO = "#444444"
COLOR_MUTED = "#6b6b6b"
LEVEL_COLORS = {"info": COLOR_INFO, "success": COLOR_SUCCESS,
                "error": COLOR_ERROR, "warn": COLOR_WARN}

# --------------------------------------------------------------------------- #
# Fonts
# --------------------------------------------------------------------------- #
_font_family: Optional[str] = None


def pick_font(root: tk.Misc) -> str:
    """Choose the first installed font from ``config.LAO_FONT_CANDIDATES``.

    Windows ships *Leelawadee UI* / *DokChampa*, macOS ships *Lao Sangam MN* /
    *Lao MN*, all of which contain Lao glyphs.
    """
    global _font_family
    if _font_family is None:
        installed = {f.lower(): f for f in tkfont.families(root)}
        for cand in config.LAO_FONT_CANDIDATES:
            if cand.lower() in installed:
                _font_family = installed[cand.lower()]
                break
        else:
            _font_family = tkfont.nametofont("TkDefaultFont").actual("family")
        log.info("UI font: %s", _font_family)
    return _font_family


def font(size: int = 14, bold: bool = False) -> ctk.CTkFont:
    """A :class:`CTkFont` in the selected Lao-capable family."""
    return ctk.CTkFont(family=_font_family or "TkDefaultFont", size=size,
                       weight="bold" if bold else "normal")


def tk_font(size: int = 12, bold: bool = False) -> tuple:
    """Font tuple for plain-tk / ttk widgets (e.g. ``Treeview``)."""
    return (_font_family or "TkDefaultFont", size, "bold" if bold else "normal")


# --------------------------------------------------------------------------- #
# Base screen
# --------------------------------------------------------------------------- #
class Screen(ctk.CTkFrame):
    """A full-window page.  ``on_show`` / ``on_hide`` are called by the App."""

    def __init__(self, master: tk.Misc, app: "object") -> None:
        super().__init__(master, fg_color="transparent")
        self.app = app

    def on_show(self) -> None:
        """Called when the screen becomes visible."""

    def on_hide(self) -> None:
        """Called before the screen is hidden - release cameras / threads here."""


class StatusLabel(ctk.CTkLabel):
    """Label that shows a coloured message by level (info/success/error/warn)."""

    def __init__(self, master: tk.Misc, **kw) -> None:
        kw.setdefault("font", font(16))
        kw.setdefault("wraplength", 460)
        kw.setdefault("justify", "left")
        kw.setdefault("anchor", "w")
        super().__init__(master, text="", **kw)

    def set(self, text: str, level: str = "info") -> None:
        self.configure(text=text, text_color=LEVEL_COLORS.get(level, COLOR_INFO))


# --------------------------------------------------------------------------- #
# Camera preview widget
# --------------------------------------------------------------------------- #
class CameraView(tk.Label):
    """A ``tk.Label`` that displays BGR frames via ``ImageTk.PhotoImage``."""

    def __init__(self, master: tk.Misc, size: tuple[int, int] = (560, 420)) -> None:
        super().__init__(master, background="#202124", foreground="#cccccc",
                         width=size[0], height=size[1], compound="center",
                         font=tk_font(14), wraplength=size[0] - 40)
        self.size = size
        self._photo: Optional[ImageTk.PhotoImage] = None
        self.show_text("ກ້ອງຍັງບໍ່ທັນເປີດ")

    def show_text(self, text: str) -> None:
        """Replace the picture with a text placeholder."""
        self._photo = None
        self.configure(image="", text=text)

    def show_frame(self, frame_bgr: np.ndarray, mirror: bool = False) -> None:
        """Draw a frame, letter-boxed to the widget size."""
        if mirror:
            frame_bgr = cv2.flip(frame_bgr, 1)
        h, w = frame_bgr.shape[:2]
        scale = min(self.size[0] / w, self.size[1] / h)
        resized = cv2.resize(frame_bgr, (int(w * scale), int(h * scale)),
                             interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        self._photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.configure(image=self._photo, text="")


def draw_box(frame: np.ndarray, box: tuple[int, int, int, int],
             color: tuple[int, int, int] = (0, 200, 0)) -> None:
    """Draw a rectangle (x, y, w, h) in place."""
    x, y, w, h = box
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)


def draw_polygon(frame: np.ndarray, points: np.ndarray,
                 color: tuple[int, int, int] = (0, 200, 0)) -> None:
    """Outline a detected QR code in place."""
    cv2.polylines(frame, [points.astype(np.int32).reshape(-1, 1, 2)], True, color, 3)


# --------------------------------------------------------------------------- #
# Camera lifecycle helper shared by register + check-in screens
# --------------------------------------------------------------------------- #
class CameraScreen(Screen):
    """Screen with a live preview driven by ``after()``.

    Subclasses provide ``self.camera_view`` (a :class:`CameraView`) and override
    :meth:`on_camera_ready`, :meth:`on_camera_error` and :meth:`on_frame`.
    """

    mirror_preview: bool = True

    def __init__(self, master: tk.Misc, app: object) -> None:
        super().__init__(master, app)
        self.camera: Optional[CameraStream] = None
        self.camera_view: Optional[CameraView] = None
        self._tick_id: Optional[str] = None
        self._open_id: Optional[str] = None
        self._last_frame_id = -1

    # -- hooks ------------------------------------------------------------- #
    def on_camera_ready(self) -> None:
        """Camera opened successfully."""

    def on_camera_error(self, message: str) -> None:
        """Camera could not be opened / died."""

    def on_frame(self, frame: np.ndarray, frame_id: int) -> Optional[np.ndarray]:
        """Handle a new frame; return an annotated copy to display (or None)."""
        return None

    # -- lifecycle --------------------------------------------------------- #
    def start_camera(self) -> None:
        """Open the camera shortly (lets the 'opening...' text render first)."""
        self.stop_camera()
        if self.camera_view is not None:
            self.camera_view.show_text("ກຳລັງເປີດກ້ອງ...")
        self._open_id = self.after(60, self._open_camera)

    def _open_camera(self) -> None:
        self._open_id = None
        cam = CameraStream()
        try:
            cam.open()
        except CameraError as exc:
            if self.camera_view is not None:
                self.camera_view.show_text(str(exc))
            self.on_camera_error(str(exc))
            return
        self.camera = cam
        self._last_frame_id = -1
        self.on_camera_ready()
        self._tick()

    def _tick(self) -> None:
        cam = self.camera
        if cam is None:
            return
        if cam.failed:
            self.stop_camera()
            msg = "ກ້ອງຢຸດເຮັດວຽກ ກະລຸນາກວດສອບການເຊື່ອມຕໍ່"
            if self.camera_view is not None:
                self.camera_view.show_text(msg)
            self.on_camera_error(msg)
            return
        frame, fid = cam.read()
        if frame is not None and fid != self._last_frame_id:
            self._last_frame_id = fid
            try:
                shown = self.on_frame(frame, fid)
            except Exception:  # never let a bug kill the render loop
                log.exception("on_frame failed")
                shown = None
            if self.camera_view is not None:
                self.camera_view.show_frame(shown if shown is not None else frame,
                                            mirror=self.mirror_preview)
        self._tick_id = self.after(config.PREVIEW_FPS_MS, self._tick)

    def stop_camera(self) -> None:
        """Cancel timers and release the device."""
        for attr in ("_tick_id", "_open_id"):
            after_id = getattr(self, attr)
            if after_id is not None:
                try:
                    self.after_cancel(after_id)
                except tk.TclError:
                    pass
                setattr(self, attr, None)
        cam, self.camera = self.camera, None
        if cam is not None:
            cam.release()

    def on_hide(self) -> None:
        self.stop_camera()


def run_later(widget: tk.Misc, ms: int, fn: Callable[[], None]) -> Optional[str]:
    """``widget.after`` that silently ignores a destroyed widget."""
    try:
        return widget.after(ms, fn)
    except tk.TclError:
        return None


def poll_future(widget: tk.Misc, future: "Future",
                callback: Callable[["Future"], None], interval_ms: int = 40) -> None:
    """Call ``callback(future)`` on the Tk thread once ``future`` has finished.

    Worker threads must never touch Tk widgets; they only return values, and this
    helper hands the result back through ``after()``.
    """
    def _check() -> None:
        if future.done():
            callback(future)
        else:
            run_later(widget, interval_ms, _check)

    run_later(widget, interval_ms, _check)


# --------------------------------------------------------------------------- #
# QR save / PDF dialogs shared by the registration and admin screens
# --------------------------------------------------------------------------- #
def save_qr_png_dialog(parent: tk.Misc, user_code: str, qr_path: "Path") -> Optional[str]:
    """Ask where to copy the QR PNG; returns the target path or None if cancelled.

    Raises:
        OSError: the copy failed.
    """
    target = filedialog.asksaveasfilename(
        parent=parent, title="ບັນທຶກຮູບ QR Code", defaultextension=".png",
        initialfile=f"{user_code}.png", filetypes=[("PNG image", "*.png")])
    if not target:
        return None
    shutil.copyfile(qr_path, target)
    return target


def export_qr_pdf_dialog(parent: tk.Misc, user_code: str, full_name: str,
                         phone: str, qr_path: "Path") -> Optional[str]:
    """Ask where to save the PDF card; returns the path or None if cancelled.

    Raises:
        qr_utils.QRError: PDF creation failed.
    """
    target = filedialog.asksaveasfilename(
        parent=parent, title="ສົ່ງອອກ QR Code ເປັນ PDF", defaultextension=".pdf",
        initialfile=f"{user_code}.pdf", filetypes=[("PDF", "*.pdf")])
    if not target:
        return None
    qr_utils.export_qr_pdf(user_code, full_name, phone, qr_path, Path(target))
    return target
