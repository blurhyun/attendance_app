"""Registration screen: form + consent + 5 face samples -> user, embeddings, QR.

Flow
----
1. The user types name / phone and ticks the privacy consent.
2. The "Capture" button grabs the latest webcam frame; a worker thread detects
   the face and computes its embedding (the frame is discarded afterwards - only
   the embedding is kept in memory).
3. After ``FACE_SAMPLES_REQUIRED`` good samples the "Register" button saves the
   user + embeddings in one DB transaction, generates ``USR-xxxx`` and its QR.
4. The QR is displayed with *Save* and *Export PDF* buttons.
"""
from __future__ import annotations

import logging
import tkinter as tk
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from tkinter import messagebox
from typing import Optional

import cv2
import numpy as np
from PIL import Image

import config
import face_utils
import qr_utils
from db import (Database, DatabaseError, DuplicatePhoneError, User,
                ValidationError, validate_name, validate_phone)
from ui_common import (CameraScreen, CameraView, StatusLabel, COLOR_MUTED,
                       COLOR_PRIMARY, ctk, export_qr_pdf_dialog, font, poll_future,
                       save_qr_png_dialog)

log = logging.getLogger(__name__)

POSE_PROMPTS = (
    "ເບິ່ງກົງໃສ່ກ້ອງ",
    "ຫັນໜ້າໄປທາງຊ້າຍເລັກນ້ອຍ",
    "ຫັນໜ້າໄປທາງຂວາເລັກນ້ອຍ",
    "ເງີຍໜ້າຂຶ້ນເລັກນ້ອຍ",
    "ຍິ້ມ ແລະ ເບິ່ງກົງໃສ່ກ້ອງ",
)

CONSENT_TEXT = (
    "ຂ້າພະເຈົ້າຍິນຍອມໃຫ້ລະບົບເກັບ “ຂໍ້ມູນລັກສະນະໃບໜ້າ (ເວັກເຕີຕົວເລກ)” ເພື່ອໃຊ້ຢືນຢັນຕົວຕົນ"
    "ໃນການເຊັກຊື່ ລະບົບ ບໍ່ເກັບຮູບຖ່າຍ ແລະ ຂ້າພະເຈົ້າສາມາດຂໍໃຫ້ຜູ້ດູແລລຶບຂໍ້ມູນໄດ້ທຸກເມື່ອ"
)


class RegisterScreen(CameraScreen):
    """Create a new user with face samples and a personal QR code."""

    def __init__(self, master: tk.Misc, app) -> None:
        super().__init__(master, app)
        self.db: Database = app.db
        self.qr_gen = qr_utils.QRGenerator()
        self._executor: Optional[ThreadPoolExecutor] = None
        self._encodings: list[np.ndarray] = []
        self._busy = False
        self._camera_ready = False
        self._model_ready = False
        self._saved_user: Optional[User] = None
        self._saved_qr: Optional[Path] = None
        self._qr_image: Optional[ctk.CTkImage] = None
        self._build()

    # ------------------------------------------------------------------ #
    # UI construction
    # ------------------------------------------------------------------ #
    def _build(self) -> None:
        self.grid_columnconfigure(0, weight=0)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(1, weight=1)

        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(row=0, column=0, columnspan=2, sticky="ew", padx=20, pady=(14, 4))
        ctk.CTkButton(header, text="← ກັບເມນູຫຼັກ", width=130, font=font(14),
                      fg_color="gray50", hover_color="gray35",
                      command=self.app.go_home).pack(side="left")
        ctk.CTkLabel(header, text="ລົງທະບຽນຜູ້ໃຊ້ໃໝ່", font=font(26, True)
                     ).pack(side="left", padx=20)

        # ---- left: form --------------------------------------------------
        self.form = ctk.CTkFrame(self, width=470)
        self.form.grid(row=1, column=0, sticky="ns", padx=(20, 10), pady=10)
        self.form.grid_propagate(False)

        ctk.CTkLabel(self.form, text="ຊື່ ແລະ ນາມສະກຸນ", font=font(15)
                     ).pack(anchor="w", padx=18, pady=(16, 0))
        self.name_var = tk.StringVar()
        self.name_entry = ctk.CTkEntry(self.form, textvariable=self.name_var,
                                       font=font(16), height=36,
                                       placeholder_text="ເຊັ່ນ ທ້າວ ສົມຊາຍ ໃຈດີ")
        self.name_entry.pack(fill="x", padx=18, pady=(2, 8))

        ctk.CTkLabel(self.form, text="ເບີໂທລະສັບ", font=font(15)
                     ).pack(anchor="w", padx=18)
        self.phone_var = tk.StringVar()
        self.phone_entry = ctk.CTkEntry(self.form, textvariable=self.phone_var,
                                        font=font(16), height=36,
                                        placeholder_text="ເຊັ່ນ 02055551234")
        self.phone_entry.pack(fill="x", padx=18, pady=(2, 8))

        self.consent_var = tk.BooleanVar(value=False)
        self.consent_box = ctk.CTkCheckBox(
            self.form, text=CONSENT_TEXT, variable=self.consent_var, font=font(13),
            command=self._refresh_buttons, checkbox_width=22, checkbox_height=22)
        self.consent_box._text_label.configure(wraplength=380, justify="left")
        self.consent_box.pack(anchor="w", padx=18, pady=(6, 10))

        self.progress_label = ctk.CTkLabel(self.form, text="", font=font(18, True),
                                           text_color=COLOR_PRIMARY)
        self.progress_label.pack(anchor="w", padx=18)
        self.progress_bar = ctk.CTkProgressBar(self.form)
        self.progress_bar.pack(fill="x", padx=18, pady=(4, 6))
        self.pose_label = ctk.CTkLabel(self.form, text="", font=font(15),
                                       text_color=COLOR_MUTED)
        self.pose_label.pack(anchor="w", padx=18)

        self.status = StatusLabel(self.form)
        self.status.pack(fill="x", padx=18, pady=(10, 4))

        btns = ctk.CTkFrame(self.form, fg_color="transparent")
        btns.pack(fill="x", padx=18, pady=(8, 4))
        self.capture_btn = ctk.CTkButton(btns, text="📷 ຖ່າຍພາບໃບໜ້າ", height=42,
                                         font=font(16, True), command=self._on_capture)
        self.capture_btn.pack(fill="x", pady=3)
        self.save_btn = ctk.CTkButton(btns, text="✔ ບັນທຶກການລົງທະບຽນ", height=42,
                                      font=font(16, True), fg_color="#1e8e3e",
                                      hover_color="#166a2e", command=self._on_save)
        self.save_btn.pack(fill="x", pady=3)
        self.reset_btn = ctk.CTkButton(btns, text="↺ ເລີ່ມຖ່າຍພາບໃໝ່", height=34,
                                       font=font(14), fg_color="gray50",
                                       hover_color="gray35", command=self._on_reset)
        self.reset_btn.pack(fill="x", pady=3)

        # ---- right: camera / result ---------------------------------------
        self.right = ctk.CTkFrame(self)
        self.right.grid(row=1, column=1, sticky="nsew", padx=(10, 20), pady=10)
        self.right.grid_columnconfigure(0, weight=1)
        self.right.grid_rowconfigure(0, weight=1)

        self.camera_frame = ctk.CTkFrame(self.right, fg_color="transparent")
        self.camera_frame.grid(row=0, column=0)
        self.camera_view = CameraView(self.camera_frame, (560, 420))
        self.camera_view.pack(padx=10, pady=10)
        ctk.CTkLabel(self.camera_frame,
                     text="ຈັດໃບໜ້າໃຫ້ຢູ່ໃນວົງມົນ ມີແສງສະຫວ່າງພຽງພໍ ແລະ ມີພຽງຄົນດຽວໃນພາບ",
                     font=font(14), text_color=COLOR_MUTED).pack()

        self.result_frame = ctk.CTkFrame(self.right, fg_color="transparent")
        self.result_frame.grid(row=0, column=0)
        self.result_title = ctk.CTkLabel(self.result_frame, text="", font=font(22, True),
                                         text_color="#1e8e3e")
        self.result_title.pack(pady=(10, 2))
        self.result_info = ctk.CTkLabel(self.result_frame, text="", font=font(17))
        self.result_info.pack()
        self.qr_label = ctk.CTkLabel(self.result_frame, text="")
        self.qr_label.pack(pady=10)
        row = ctk.CTkFrame(self.result_frame, fg_color="transparent")
        row.pack()
        self.save_qr_btn = ctk.CTkButton(row, text="💾 ບັນທຶກຮູບ QR", width=150,
                                         font=font(15), command=self._save_qr_as)
        self.save_qr_btn.pack(side="left", padx=5)
        self.pdf_btn = ctk.CTkButton(row, text="📄 ສົ່ງອອກເປັນ PDF", width=150,
                                     font=font(15), command=self._export_pdf)
        self.pdf_btn.pack(side="left", padx=5)
        ctk.CTkButton(self.result_frame, text="＋ ລົງທະບຽນຄົນຕໍ່ໄປ", font=font(15),
                      fg_color="#1e8e3e", hover_color="#166a2e",
                      command=self._new_registration).pack(pady=(14, 4))
        self.result_status = StatusLabel(self.result_frame, wraplength=520)
        self.result_status.pack(pady=4)
        self.result_frame.grid_remove()

    # ------------------------------------------------------------------ #
    # lifecycle
    # ------------------------------------------------------------------ #
    def on_show(self) -> None:
        self._new_registration()

    def on_hide(self) -> None:
        super().on_hide()
        self._shutdown_executor()
        self._camera_ready = False

    def _shutdown_executor(self) -> None:
        ex, self._executor = self._executor, None
        if ex is not None:
            ex.shutdown(wait=False, cancel_futures=True)

    def _new_registration(self) -> None:
        """Reset the screen to an empty form and (re)start the camera."""
        self._saved_user = None
        self._saved_qr = None
        self.result_frame.grid_remove()
        self.camera_frame.grid()
        self.name_var.set("")
        self.phone_var.set("")
        self.consent_var.set(False)
        self._encodings.clear()
        self._busy = False
        self._camera_ready = False
        self._model_ready = False
        self._set_form_enabled(True)
        self._update_progress()
        self.status.set("ກຳລັງກະກຽມກ້ອງ ແລະ ໂມເດລໃບໜ້າ...", "info")
        self._shutdown_executor()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="reg")
        warm = self._executor.submit(self._warm_up)       # load models off the UI thread
        poll_future(self, warm, self._on_warm_done)
        self.start_camera()
        self._refresh_buttons()

    @staticmethod
    def _warm_up() -> None:
        face_utils.detect_faces(np.zeros((240, 320, 3), np.uint8))

    def _on_warm_done(self, fut: Future) -> None:
        try:
            fut.result()
        except face_utils.FaceError as exc:
            self.status.set(str(exc), "error")
            return
        except Exception as exc:  # noqa: BLE001
            log.exception("warm-up failed")
            self.status.set(f"ໂຫຼດໂມເດລໃບໜ້າບໍ່ສຳເລັດ: {exc}", "error")
            return
        self._model_ready = True
        self._announce_ready()
        self._refresh_buttons()

    # ------------------------------------------------------------------ #
    # camera hooks
    # ------------------------------------------------------------------ #
    def on_camera_ready(self) -> None:
        self._camera_ready = True
        self._announce_ready()
        self._refresh_buttons()

    def on_camera_error(self, message: str) -> None:
        self._camera_ready = False
        self.status.set(message, "error")
        self._refresh_buttons()

    def on_frame(self, frame: np.ndarray, frame_id: int) -> Optional[np.ndarray]:
        """Overlay an oval guide (cheap) on the preview."""
        shown = frame.copy()
        h, w = shown.shape[:2]
        cv2.ellipse(shown, (w // 2, h // 2), (int(w * 0.20), int(h * 0.38)),
                    0, 0, 360, (255, 255, 255), 2)
        return shown

    def _announce_ready(self) -> None:
        if self._camera_ready and self._model_ready and not self._busy:
            if not self.consent_var.get():
                self.status.set("ກະລຸນາປ້ອນຂໍ້ມູນ ແລະ ຕິກຍິນຍອມການເກັບຂໍ້ມູນກ່ອນຖ່າຍພາບ", "info")
            elif len(self._encodings) < config.FACE_SAMPLES_REQUIRED:
                self.status.set("ພ້ອມແລ້ວ ກົດ “ຖ່າຍພາບໃບໜ້າ”", "info")

    # ------------------------------------------------------------------ #
    # button state
    # ------------------------------------------------------------------ #
    def _set_form_enabled(self, enabled: bool) -> None:
        state = "normal" if enabled else "disabled"
        self.name_entry.configure(state=state)
        self.phone_entry.configure(state=state)

    def _refresh_buttons(self) -> None:
        count = len(self._encodings)
        full = count >= config.FACE_SAMPLES_REQUIRED
        can_capture = (self._camera_ready and self._model_ready and not self._busy
                       and self.consent_var.get() and not full)
        self.capture_btn.configure(state="normal" if can_capture else "disabled")
        self.save_btn.configure(state="normal" if full and not self._busy else "disabled")
        self.reset_btn.configure(state="normal" if count and not self._busy else "disabled")
        if self.consent_var.get() and self._camera_ready and self._model_ready \
                and not self._busy and not full:
            self.status.set("ພ້ອມແລ້ວ ກົດ “ຖ່າຍພາບໃບໜ້າ”", "info")

    def _update_progress(self) -> None:
        n = len(self._encodings)
        total = config.FACE_SAMPLES_REQUIRED
        self.progress_label.configure(text=f"ຖ່າຍພາບແລ້ວ {n} / {total}")
        self.progress_bar.set(n / total)
        self.pose_label.configure(
            text=("ຄົບແລ້ວ ກົດ “ບັນທຶກການລົງທະບຽນ”" if n >= total
                  else f"ພາບທີ {n + 1}: {POSE_PROMPTS[n % len(POSE_PROMPTS)]}"))

    # ------------------------------------------------------------------ #
    # actions
    # ------------------------------------------------------------------ #
    def _validate_form(self) -> Optional[tuple[str, str]]:
        """Return (name, phone) or show an error and return None."""
        try:
            name = validate_name(self.name_var.get())
            phone = validate_phone(self.phone_var.get())
        except ValidationError as exc:
            self.status.set(str(exc), "error")
            return None
        if self.db.phone_exists(phone):
            self.status.set("ເບີໂທລະສັບນີ້ຖືກລົງທະບຽນແລ້ວ", "error")
            return None
        return name, phone

    def _on_capture(self) -> None:
        if self._busy or self.camera is None or self._executor is None:
            return
        if not self.consent_var.get():
            self.status.set("ກະລຸນາຕິກຍິນຍອມກ່ອນຖ່າຍພາບໃບໜ້າ", "warn")
            return
        if not self._encodings and self._validate_form() is None:
            return
        frame, _ = self.camera.read()
        if frame is None:
            self.status.set("ຍັງບໍ່ໄດ້ຮັບພາບຈາກກ້ອງ", "warn")
            return
        self._busy = True
        self._set_form_enabled(False)
        self._refresh_buttons()
        self.status.set("ກຳລັງປະມວນຜົນໃບໜ້າ...", "info")
        fut = self._executor.submit(face_utils.encode_face, frame)
        poll_future(self, fut, self._on_capture_done)

    def _on_capture_done(self, fut: Future) -> None:
        self._busy = False
        try:
            encoding = fut.result()
        except face_utils.FaceError as exc:
            self.status.set(str(exc), "warn")
        except Exception as exc:  # noqa: BLE001
            log.exception("encode failed")
            self.status.set(f"ເກີດຂໍ້ຜິດພາດ: {exc}", "error")
        else:
            self._encodings.append(encoding)
            self._update_progress()
            if len(self._encodings) >= config.FACE_SAMPLES_REQUIRED:
                self.status.set("ຖ່າຍພາບຄົບແລ້ວ ✔", "success")
            else:
                self.status.set(f"ບັນທຶກພາບທີ {len(self._encodings)} ແລ້ວ ✔", "success")
        self._set_form_enabled(not self._encodings)
        self._refresh_buttons_keep_status()

    def _refresh_buttons_keep_status(self) -> None:
        """Refresh button states without overwriting the latest result message."""
        text = self.status.cget("text")
        color = self.status.cget("text_color")
        self._refresh_buttons()
        self.status.configure(text=text, text_color=color)

    def _on_reset(self) -> None:
        self._encodings.clear()
        self._set_form_enabled(True)
        self._update_progress()
        self.status.set("ລ້າງພາບທີ່ຖ່າຍໄວ້ແລ້ວ ເລີ່ມຖ່າຍໃໝ່ໄດ້ເລີຍ", "info")
        self._refresh_buttons_keep_status()

    def _on_save(self) -> None:
        if len(self._encodings) < config.FACE_SAMPLES_REQUIRED:
            return
        form = self._validate_form()
        if form is None:
            self._set_form_enabled(True)
            return
        name, phone = form
        self.save_btn.configure(state="disabled")
        self.status.set("ກຳລັງບັນທຶກ...", "info")
        try:
            user = self.db.create_user(name, phone, self._encodings,
                                       face_utils.current_backend_name())
        except DuplicatePhoneError as exc:
            self.status.set(str(exc), "error")
            self._refresh_buttons_keep_status()
            return
        except DatabaseError as exc:
            self.status.set(str(exc), "error")
            self._refresh_buttons_keep_status()
            return
        except Exception as exc:  # noqa: BLE001
            log.exception("create_user failed")
            self.status.set(f"ບັນທຶກຂໍ້ມູນບໍ່ສຳເລັດ: {exc}", "error")
            self._refresh_buttons_keep_status()
            return

        self._encodings.clear()                       # embeddings now live in the DB only
        self.stop_camera()
        self._saved_user = user
        try:
            self._saved_qr = self.qr_gen.generate(user.user_code)
        except qr_utils.QRError as exc:
            self._saved_qr = None
            self._show_result(user, warning=f"ບັນທຶກຜູ້ໃຊ້ແລ້ວ ແຕ່ສ້າງ QR ບໍ່ສຳເລັດ: {exc}")
            return
        self._show_result(user)

    # ------------------------------------------------------------------ #
    # result panel
    # ------------------------------------------------------------------ #
    def _show_result(self, user: User, warning: str = "") -> None:
        self.camera_frame.grid_remove()
        self.result_frame.grid()
        self.result_title.configure(text="ລົງທະບຽນສຳເລັດ ✔")
        self.result_info.configure(
            text=f"{user.full_name}\nລະຫັດຜູ້ໃຊ້: {user.user_code}   ໂທ: {user.phone}")
        if self._saved_qr and self._saved_qr.exists():
            img = Image.open(self._saved_qr).copy()
            self._qr_image = ctk.CTkImage(light_image=img, size=(250, int(250 * img.height / img.width)))
            self.qr_label.configure(image=self._qr_image, text="")
            self.save_qr_btn.configure(state="normal")
            self.pdf_btn.configure(state="normal")
        else:
            self.qr_label.configure(image=None, text="(ບໍ່ມີພາບ QR)")
            self.save_qr_btn.configure(state="disabled")
            self.pdf_btn.configure(state="disabled")
        self.result_status.set(
            warning or f"ໄຟລ໌ QR ຖືກບັນທຶກໄວ້ທີ່ {self._saved_qr}",
            "error" if warning else "info")
        self.status.set("ລົງທະບຽນຮຽບຮ້ອຍ", "success")

    def _save_qr_as(self) -> None:
        if not (self._saved_user and self._saved_qr):
            return
        try:
            target = save_qr_png_dialog(self, self._saved_user.user_code, self._saved_qr)
        except OSError as exc:
            self.result_status.set(f"ບັນທຶກບໍ່ສຳເລັດ: {exc}", "error")
            return
        if target:
            self.result_status.set(f"ບັນທຶກແລ້ວ: {target}", "success")

    def _export_pdf(self) -> None:
        if not (self._saved_user and self._saved_qr):
            return
        user = self._saved_user
        self.pdf_btn.configure(state="disabled")
        try:
            target = export_qr_pdf_dialog(self, user.user_code, user.full_name,
                                          user.phone, self._saved_qr)
            if target:
                self.result_status.set(f"ສົ່ງອອກ PDF ແລ້ວ: {target}", "success")
        except qr_utils.QRError as exc:
            self.result_status.set(str(exc), "error")
            messagebox.showerror("ຜິດພາດ", str(exc), parent=self)
        finally:
            self.pdf_btn.configure(state="normal")
