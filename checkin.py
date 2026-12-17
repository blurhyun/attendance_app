"""Check-in / check-out screen: QR scan (step 1) -> face match (step 2).

Threading model
---------------
* The Tk thread only runs ``after()`` ticks that (a) draw the latest frame and
  (b) *submit* work / *collect* finished futures.
* QR decoding, face detection/embedding/comparison run in a single-thread
  ``ThreadPoolExecutor`` ("vision"), blink detection in a second one
  ("liveness"), so the UI never blocks on OpenCV / MediaPipe.
* Only one job per executor is ever in flight; frames that arrive while a job is
  running are simply displayed, not queued.
"""
from __future__ import annotations

import logging
import time
import tkinter as tk
from concurrent.futures import Future, ThreadPoolExecutor
from enum import Enum, auto
from typing import Optional

import numpy as np

import config
import face_utils
import qr_utils
from db import Database, User
from ui_common import (CameraScreen, CameraView, StatusLabel, COLOR_ERROR,
                       COLOR_MUTED, COLOR_PRIMARY, COLOR_SUCCESS, COLOR_WARN, ctk,
                       draw_box, draw_polygon, font, poll_future)

log = logging.getLogger(__name__)

# Reasons written to failed_logs
R_BAD_QR = "QR Code ບໍ່ຖືກຕ້ອງ"
R_UNKNOWN_USER = "ບໍ່ພົບຜູ້ໃຊ້ໃນລະບົບ"
R_FACE_MISMATCH = "ໃບໜ້າບໍ່ກົງກັບເຈົ້າຂອງ QR"
R_NO_FACE = "ບໍ່ພົບໃບໜ້າ (ໝົດເວລາ)"
R_NO_BLINK = "ບໍ່ພົບການກະພິບຕາ (Liveness)"
R_NO_TEMPLATE = "ບໍ່ມີຂໍ້ມູນໃບໜ້າທີ່ໃຊ້ງານໄດ້"
R_ERROR = "ຂໍ້ຜິດພາດຂອງລະບົບ"


class State(Enum):
    STARTING = auto()     # camera / models loading
    SCAN_QR = auto()      # step 1
    VERIFY_FACE = auto()  # step 2
    RESULT = auto()       # showing success / failure banner
    ERROR = auto()        # camera or model unusable


class CheckinScreen(CameraScreen):
    """Two-factor attendance: personal QR, then face."""

    def __init__(self, master: tk.Misc, app) -> None:
        super().__init__(master, app)
        self.db: Database = app.db
        self.state = State.STARTING
        self._vision: Optional[ThreadPoolExecutor] = None
        self._live_exec: Optional[ThreadPoolExecutor] = None
        self._qr_scanner = qr_utils.QRScanner()
        self._blink = face_utils.BlinkDetector()
        self._scan_job: Optional[Future] = None
        self._match_job: Optional[Future] = None
        self._live_job: Optional[Future] = None
        self._liveness_on = False
        self._liveness_ok = True            # becomes False if mediapipe is unusable
        self._camera_ready = False
        self._models_ready = False
        self._user: Optional[User] = None
        self._known: list[np.ndarray] = []
        self._reset_face_session()
        self._overlay_qr: Optional[tuple[np.ndarray, float]] = None
        self._overlay_box: Optional[tuple[tuple[int, int, int, int], bool, float]] = None
        self._resume_at = 0.0
        self._build()

    # ------------------------------------------------------------------ #
    # UI
    # ------------------------------------------------------------------ #
    def _build(self) -> None:
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(1, weight=1)
        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(row=0, column=0, columnspan=2, sticky="ew", padx=20, pady=(14, 4))
        ctk.CTkButton(header, text="← ກັບເມນູຫຼັກ", width=130, font=font(14),
                      fg_color="gray50", hover_color="gray35",
                      command=self.app.go_home).pack(side="left")
        ctk.CTkLabel(header, text="ເຊັກຊື່ເຂົ້າ-ອອກ", font=font(26, True)
                     ).pack(side="left", padx=20)

        left = ctk.CTkFrame(self)
        left.grid(row=1, column=0, sticky="n", padx=(20, 10), pady=10)
        self.camera_view = CameraView(left, (560, 420))
        self.camera_view.pack(padx=10, pady=10)

        right = ctk.CTkFrame(self, width=430)
        right.grid(row=1, column=1, sticky="nsew", padx=(10, 20), pady=10)
        right.pack_propagate(False)

        self.step1 = ctk.CTkLabel(right, text="①  ສະແກນ QR Code", font=font(20, True),
                                  anchor="w")
        self.step1.pack(fill="x", padx=20, pady=(20, 2))
        self.step2 = ctk.CTkLabel(right, text="②  ສະແກນໃບໜ້າ", font=font(20, True),
                                  anchor="w")
        self.step2.pack(fill="x", padx=20, pady=2)
        self.liveness_label = ctk.CTkLabel(right, text="", font=font(14),
                                           text_color=COLOR_MUTED, anchor="w")
        self.liveness_label.pack(fill="x", padx=20, pady=(2, 8))

        self.status = StatusLabel(right, wraplength=380, font=font(17))
        self.status.pack(fill="x", padx=20, pady=6)

        self.user_label = ctk.CTkLabel(right, text="", font=font(18, True),
                                       anchor="w", wraplength=380, justify="left")
        self.user_label.pack(fill="x", padx=20, pady=2)

        self.banner = ctk.CTkFrame(right, corner_radius=12)
        self.banner_title = ctk.CTkLabel(self.banner, text="", font=font(24, True),
                                         wraplength=370)
        self.banner_title.pack(padx=14, pady=(14, 2))
        self.banner_detail = ctk.CTkLabel(self.banner, text="", font=font(16),
                                          wraplength=370, justify="center")
        self.banner_detail.pack(padx=14, pady=(0, 14))
        self.banner.pack(fill="x", padx=20, pady=12)
        self.banner.pack_forget()

        self.cancel_btn = ctk.CTkButton(right, text="ຍົກເລີກ / ສະແກນ QR ໃໝ່", height=38,
                                        font=font(15), fg_color="gray50",
                                        hover_color="gray35", command=self._cancel_face)
        self.cancel_btn.pack(side="bottom", padx=20, pady=20, fill="x")
        self.cancel_btn.configure(state="disabled")

    # ------------------------------------------------------------------ #
    # lifecycle
    # ------------------------------------------------------------------ #
    def on_show(self) -> None:
        self._liveness_on = self.db.get_bool(config.SETTING_LIVENESS, False)
        self._liveness_ok = True
        self.liveness_label.configure(
            text=("ກວດຈັບການກະພິບຕາ: ເປີດ" if self._liveness_on
                  else "ກວດຈັບການກະພິບຕາ: ປິດ (ເປີດໄດ້ໃນໜ້າແອັດມິນ > ຕັ້ງຄ່າ)"))
        self._user = None
        self._camera_ready = False
        self._models_ready = False
        self._reset_face_session()
        self._cancel_jobs()
        self._set_state(State.STARTING)
        self.status.set("ກຳລັງກະກຽມກ້ອງ ແລະ ໂມເດລ...", "info")
        self._hide_banner()
        self._vision = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vision")
        self._live_exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix="live")
        warm = self._vision.submit(self._warm_up)
        poll_future(self, warm, self._on_warm_done)
        if self._liveness_on:
            lw = self._live_exec.submit(self._warm_up_liveness)
            poll_future(self, lw, self._on_live_warm_done)
        self.start_camera()

    def on_hide(self) -> None:
        super().on_hide()
        self._cancel_jobs()
        self.state = State.STARTING

    def _cancel_jobs(self) -> None:
        for name in ("_vision", "_live_exec"):
            ex = getattr(self, name)
            if ex is not None:
                ex.shutdown(wait=False, cancel_futures=True)
                setattr(self, name, None)
        self._scan_job = self._match_job = self._live_job = None

    @staticmethod
    def _warm_up() -> None:
        face_utils.detect_faces(np.zeros((240, 320, 3), np.uint8))

    def _warm_up_liveness(self) -> None:
        self._blink.update(np.zeros((240, 320, 3), np.uint8))

    def _on_warm_done(self, fut: Future) -> None:
        try:
            fut.result()
        except Exception as exc:  # noqa: BLE001
            log.exception("model warm-up failed")
            self._fatal(str(exc) if isinstance(exc, face_utils.FaceError)
                        else f"ໂຫຼດໂມເດລບໍ່ສຳເລັດ: {exc}")
            return
        self._models_ready = True
        self._maybe_start_scanning()

    def _on_live_warm_done(self, fut: Future) -> None:
        try:
            fut.result()
        except Exception as exc:  # noqa: BLE001
            log.exception("liveness warm-up failed")
            self._liveness_ok = False
            self.liveness_label.configure(
                text="ໃຊ້ກວດຈັບການກະພິບຕາບໍ່ໄດ້ (ປິດໄດ້ໃນໜ້າແອັດມິນ > ຕັ້ງຄ່າ)",
                text_color=COLOR_ERROR)
            log.error("liveness unavailable: %s", exc)

    # camera hooks ---------------------------------------------------------
    def on_camera_ready(self) -> None:
        self._camera_ready = True
        self._maybe_start_scanning()

    def on_camera_error(self, message: str) -> None:
        self._fatal(message)

    def _fatal(self, message: str) -> None:
        self._set_state(State.ERROR)
        self.status.set(message, "error")

    def _maybe_start_scanning(self) -> None:
        if (self.state is State.STARTING and self._camera_ready
                and self._models_ready):
            self._enter_scan_qr()

    # ------------------------------------------------------------------ #
    # state machine
    # ------------------------------------------------------------------ #
    def _set_state(self, state: State) -> None:
        self.state = state
        if state in (State.STARTING, State.SCAN_QR):
            self.mirror_preview = False           # QR text must not be mirrored
        elif state is State.VERIFY_FACE:
            self.mirror_preview = True
        active, idle = ("#1f6aa5", "gray55")
        self.step1.configure(
            text_color=active if state is State.SCAN_QR else idle)
        self.step2.configure(
            text_color=active if state is State.VERIFY_FACE else idle)
        self.cancel_btn.configure(
            state="normal" if state is State.VERIFY_FACE else "disabled")

    def _enter_scan_qr(self) -> None:
        self._user = None
        self._known = []
        self._reset_face_session()
        self._overlay_qr = self._overlay_box = None
        self._hide_banner()
        self.user_label.configure(text="")
        self._set_state(State.SCAN_QR)
        self.status.set("ຍື່ນ QR Code ຂອງທ່ານໃຫ້ກ້ອງສະແກນ", "info")

    def _enter_verify_face(self, user: User, known: list[np.ndarray]) -> None:
        self._user = user
        self._known = known
        self._reset_face_session()
        self._face_deadline = time.monotonic() + config.FACE_TIMEOUT_SEC
        self._set_state(State.VERIFY_FACE)
        self.user_label.configure(text=f"ສະບາຍດີ {user.full_name} ({user.user_code})")
        if self._liveness_on and self._live_exec is not None:
            self._live_exec.submit(self._blink.reset)
        self.status.set(self._face_prompt(), "info")

    def _face_prompt(self) -> str:
        if self._liveness_on:
            return "ເບິ່ງກົງໃສ່ກ້ອງ ແລະ ກະພິບຕາ 1 ຄັ້ງ"
        return "ເບິ່ງກົງໃສ່ກ້ອງ ໃຫ້ເຫັນໃບໜ້າຊັດເຈນ"

    def _reset_face_session(self) -> None:
        self._match_hits = 0
        self._mismatch_frames = 0
        self._saw_face = False
        self._best_score = -1.0
        self._face_ok = False
        self._live_ok = False
        self._blinks = 0
        self._face_deadline = 0.0
        self._last_face_error = ""

    def _cancel_face(self) -> None:
        if self.state is State.VERIFY_FACE:
            self._enter_scan_qr()

    # ------------------------------------------------------------------ #
    # per-frame driver
    # ------------------------------------------------------------------ #
    def on_frame(self, frame: np.ndarray, frame_id: int) -> Optional[np.ndarray]:
        now = time.monotonic()
        if self.state is State.SCAN_QR:
            self._drive_qr(frame)
        elif self.state is State.VERIFY_FACE:
            self._drive_face(frame, now)
        elif self.state is State.RESULT and now >= self._resume_at:
            self._enter_scan_qr()
        return self._annotate(frame, now)

    def _annotate(self, frame: np.ndarray, now: float) -> Optional[np.ndarray]:
        shown = None
        if self._overlay_qr and now - self._overlay_qr[1] < 0.6:
            shown = frame.copy()
            draw_polygon(shown, self._overlay_qr[0])
        if self._overlay_box and now - self._overlay_box[2] < 0.6:
            shown = frame.copy() if shown is None else shown
            box, ok, _ = self._overlay_box
            draw_box(shown, box, (0, 200, 0) if ok else (0, 0, 255))
        return shown

    # -- step 1 -------------------------------------------------------------
    def _drive_qr(self, frame: np.ndarray) -> None:
        if self._scan_job is not None:
            if self._scan_job.done():
                job, self._scan_job = self._scan_job, None
                self._on_qr_result(job)
            return
        if self._vision is not None:
            self._scan_job = self._vision.submit(self._qr_scanner.scan, frame)

    def _on_qr_result(self, job: Future) -> None:
        if self.state is not State.SCAN_QR:
            return
        try:
            result = job.result()
        except Exception as exc:  # noqa: BLE001
            log.exception("QR scan crashed")
            self.status.set(f"ສະແກນ QR ຜິດພາດ: {exc}", "error")
            return
        if result is None:
            return
        if result.points is not None:
            self._overlay_qr = (result.points, time.monotonic())
        self._handle_qr_text(result.text)

    def _handle_qr_text(self, text: str) -> None:
        if not qr_utils.is_valid_user_code(text):
            self._reject(R_BAD_QR, None, f"payload={text[:80]!r}",
                         "QR Code ບໍ່ຖືກຕ້ອງ (ບໍ່ແມ່ນ QR ຂອງລະບົບນີ້)")
            return
        user = self.db.get_user_by_code(text)
        if user is None:
            self._reject(R_UNKNOWN_USER, text, "", f"ບໍ່ພົບຜູ້ໃຊ້ລະຫັດ {text} ໃນລະບົບ")
            return
        since = self.db.seconds_since_last_scan(user.id)
        if since is not None and since < config.MIN_SECONDS_BETWEEN_SCANS:
            wait = int(config.MIN_SECONDS_BETWEEN_SCANS - since) + 1
            self._show_result(False, "ສະແກນຊ້ຳໄວເກີນໄປ",
                              f"{user.full_name}\nກະລຸນາລໍຖ້າອີກ {wait} ວິນາທີ", level="warn")
            return
        known = self.db.get_encodings(user.id, backend=face_utils.current_backend_name())
        if not known:
            self._reject(R_NO_TEMPLATE, user.user_code,
                         "ບໍ່ມີ embedding ຂອງ backend ປັດຈຸບັນ",
                         "ບໍ່ມີຂໍ້ມູນໃບໜ້າທີ່ໃຊ້ງານໄດ້ ກະລຸນາລົງທະບຽນໃໝ່")
            return
        if self._liveness_on and not self._liveness_ok:
            self._reject(R_ERROR, user.user_code, "liveness unavailable",
                         "ກວດຈັບການກະພິບຕາບໍ່ໄດ້ ກະລຸນາແຈ້ງແອັດມິນ")
            return
        self._enter_verify_face(user, known)

    # -- step 2 -------------------------------------------------------------
    def _drive_face(self, frame: np.ndarray, now: float) -> None:
        # collect finished jobs
        if self._match_job is not None and self._match_job.done():
            job, self._match_job = self._match_job, None
            self._on_match_result(job, now)
        if self._live_job is not None and self._live_job.done():
            job, self._live_job = self._live_job, None
            self._on_live_result(job)
        if self.state is not State.VERIFY_FACE:
            return
        # completion / timeout
        if self._face_ok and (self._live_ok or not self._liveness_on):
            self._finish_success()
            return
        if self._mismatch_frames >= config.FACE_MAX_MISMATCH_FRAMES and not self._face_ok:
            self._finish_face_failure(now, mismatch=True)
            return
        if now >= self._face_deadline:
            self._finish_face_failure(now)
            return
        # submit new work
        if self._vision is not None and self._match_job is None and not self._face_ok:
            self._match_job = self._vision.submit(self._job_match, frame, self._known)
        if (self._liveness_on and self._live_exec is not None
                and self._live_job is None and not self._live_ok):
            self._live_job = self._live_exec.submit(self._blink.update, frame)

    @staticmethod
    def _job_match(frame: np.ndarray, known: list[np.ndarray]):
        encoding, box = face_utils.encode_face_with_box(frame)
        return face_utils.compare_faces(known, encoding), box

    def _on_match_result(self, job: Future, now: float) -> None:
        try:
            match, box = job.result()
        except face_utils.MultipleFacesError as exc:
            self._last_face_error = str(exc)
            self.status.set(str(exc), "warn")
            return
        except face_utils.FaceError as exc:        # no face / too small
            self._last_face_error = str(exc)
            self.status.set(str(exc), "warn")
            return
        except Exception as exc:  # noqa: BLE001
            log.exception("face match crashed")
            self._finish_error(f"ປະມວນຜົນໃບໜ້າຜິດພາດ: {exc}")
            return
        self._saw_face = True
        self._best_score = max(self._best_score, match.score)
        self._overlay_box = ((box.x, box.y, box.w, box.h), match.matched, now)
        if match.matched:
            self._match_hits += 1
            self._mismatch_frames = 0
            if self._match_hits >= config.FACE_CONFIRM_FRAMES:
                self._face_ok = True
        else:
            self._match_hits = 0
            self._mismatch_frames += 1
            if self._mismatch_frames >= config.FACE_MAX_MISMATCH_FRAMES:
                self._finish_face_failure(now, mismatch=True)
                return
        if not self._face_ok:
            self.status.set(self._face_prompt(), "info")
        elif self._liveness_on and not self._live_ok:
            self.status.set("ໃບໜ້າກົງແລ້ວ ✔ ກະລຸນາກະພິບຕາ 1 ຄັ້ງ", "info")

    def _on_live_result(self, job: Future) -> None:
        try:
            state = job.result()
        except Exception as exc:  # noqa: BLE001
            log.exception("liveness crashed")
            self._finish_error(f"ກວດຈັບການກະພິບຕາຜິດພາດ: {exc}")
            return
        self._blinks = state.blinks
        if state.live:
            self._live_ok = True

    # -- outcomes -------------------------------------------------------------
    def _finish_success(self) -> None:
        assert self._user is not None
        try:
            rec = self.db.record_attendance(self._user)
        except Exception as exc:  # noqa: BLE001
            log.exception("record_attendance failed")
            self._finish_error(f"ບັນທຶກເວລາບໍ່ສຳເລັດ: {exc}")
            return
        word = "ເຊັກອິນ (ເຂົ້າວຽກ)" if rec.action == "IN" else "ເຊັກເອົາ (ອອກວຽກ)"
        self._show_result(True, f"{word}ສຳເລັດ",
                          f"{rec.user.full_name}\n{rec.timestamp}")

    def _finish_face_failure(self, now: float, mismatch: bool = False) -> None:
        assert self._user is not None
        code = self._user.user_code
        if not self._saw_face:
            self._reject(R_NO_FACE, code, self._last_face_error,
                         "ບໍ່ພົບໃບໜ້າພາຍໃນເວລາທີ່ກຳນົດ ກະລຸນາສະແກນ QR ໃໝ່")
        elif not self._face_ok:
            self._reject(R_FACE_MISMATCH, code, f"best_score={self._best_score:.3f}",
                         "ໃບໜ້າບໍ່ກົງກັບເຈົ້າຂອງ QR Code (ປະຕິເສດທັນທີ)")
        else:
            self._reject(R_NO_BLINK, code, f"blinks={self._blinks}",
                         "ບໍ່ພົບການກະພິບຕາ (ກວດສອບຄວາມມີຊີວິດ) ກະລຸນາລອງໃໝ່")

    def _finish_error(self, message: str) -> None:
        code = self._user.user_code if self._user else None
        self._reject(R_ERROR, code, message, message)

    def _reject(self, reason: str, user_code: Optional[str], detail: str,
                message: str) -> None:
        """Log the failed attempt and show an error banner."""
        try:
            self.db.log_failure(reason, user_code, detail)
        except Exception:  # noqa: BLE001
            log.exception("could not write failed_logs")
        self._show_result(False, "ບໍ່ຜ່ານການຢືນຢັນ", message)

    def _show_result(self, ok: bool, title: str, detail: str,
                     level: Optional[str] = None) -> None:
        self._scan_job = self._match_job = self._live_job = None
        self._set_state(State.RESULT)
        self._resume_at = time.monotonic() + config.RESULT_DISPLAY_SEC
        colour = COLOR_SUCCESS if ok else (COLOR_WARN if level == "warn" else COLOR_ERROR)
        bg = "#e6f4ea" if ok else ("#fef3e0" if level == "warn" else "#fce8e6")
        self.banner.configure(fg_color=bg)
        self.banner_title.configure(text=("✔ " if ok else "✖ ") + title, text_color=colour)
        self.banner_detail.configure(text=detail, text_color="#202124")
        self.banner.pack(fill="x", padx=20, pady=12)
        self.status.set("ພ້ອມສະແກນຄົນຕໍ່ໄປໃນອີກສັກຄູ່...", "info")

    def _hide_banner(self) -> None:
        self.banner.pack_forget()
