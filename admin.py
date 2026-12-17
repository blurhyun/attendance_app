"""Admin panel: login, users, attendance history, dashboard, failed log, settings.

Everything here talks to :class:`db.Database`; exports go through
:func:`export_attendance` (pandas + openpyxl / CSV) so they can be unit tested
without a GUI.
"""
from __future__ import annotations

import logging
import sqlite3
import time
import tkinter as tk
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import date, datetime, timedelta
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Callable, Optional, Sequence

import numpy as np
import pandas as pd
from PIL import Image

import config
import face_utils
import qr_utils
from db import Database, DatabaseError, User, ValidationError
from ui_common import (COLOR_ERROR, COLOR_MUTED, COLOR_PRIMARY, COLOR_SUCCESS, Screen,
                       StatusLabel, ctk, export_qr_pdf_dialog, font, poll_future,
                       save_qr_png_dialog, tk_font)

log = logging.getLogger(__name__)

ACTION_LO = {"IN": "ເຂົ້າວຽກ", "OUT": "ອອກວຽກ"}


# --------------------------------------------------------------------------- #
# Export helpers (no GUI)
# --------------------------------------------------------------------------- #
class ExportError(Exception):
    """Export failed (message is Lao)."""


def attendance_dataframe(rows: Sequence[sqlite3.Row]) -> pd.DataFrame:
    """Convert attendance rows into a Lao-labelled DataFrame."""
    records = [{
        "ລຳດັບ": i,
        "ລະຫັດຜູ້ໃຊ້": r["user_code"],
        "ຊື່ ແລະ ນາມສະກຸນ": r["full_name"],
        "ປະເພດ": ACTION_LO.get(r["action"], r["action"]),
        "ວັນທີ": r["timestamp"][:10],
        "ເວລາ": r["timestamp"][11:],
    } for i, r in enumerate(rows, start=1)]
    return pd.DataFrame(records, columns=[
        "ລຳດັບ", "ລະຫັດຜູ້ໃຊ້", "ຊື່ ແລະ ນາມສະກຸນ", "ປະເພດ", "ວັນທີ", "ເວລາ"])


def export_attendance(rows: Sequence[sqlite3.Row], path: Path | str) -> Path:
    """Write ``rows`` to ``path`` (``.xlsx`` or ``.csv`` chosen by extension)."""
    path = Path(path)
    df = attendance_dataframe(rows)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix.lower() == ".csv":
            df.to_csv(path, index=False, encoding="utf-8-sig")   # BOM: Excel reads Lao
        elif path.suffix.lower() == ".xlsx":
            with pd.ExcelWriter(path, engine="openpyxl") as writer:
                df.to_excel(writer, index=False, sheet_name="Attendance")
                sheet = writer.sheets["Attendance"]
                for idx, col in enumerate(df.columns, start=1):
                    longest = max([len(str(col))] + [len(str(v)) for v in df[col]])
                    sheet.column_dimensions[
                        sheet.cell(row=1, column=idx).column_letter].width = longest + 6
        else:
            raise ExportError("ຮອງຮັບສະເພາະໄຟລ໌ .xlsx ແລະ .csv")
    except PermissionError as exc:
        raise ExportError("ຂຽນໄຟລ໌ບໍ່ໄດ້ (ໄຟລ໌ອາດເປີດຄ້າງຢູ່ໃນ Excel)") from exc
    except (OSError, ValueError, ImportError) as exc:
        raise ExportError(f"ສົ່ງອອກບໍ່ສຳເລັດ: {exc}") from exc
    return path


def parse_date(text: str) -> Optional[str]:
    """Return ``YYYY-MM-DD`` or ``None`` for empty text; ValueError if malformed."""
    text = text.strip()
    if not text:
        return None
    return datetime.strptime(text, "%Y-%m-%d").strftime("%Y-%m-%d")


# --------------------------------------------------------------------------- #
# Small reusable widgets
# --------------------------------------------------------------------------- #
class DataTable(ctk.CTkFrame):
    """A ``ttk.Treeview`` with scrollbars and Lao-friendly styling."""

    _style_ready = False

    def __init__(self, master: tk.Misc, columns: Sequence[tuple[str, str, int]],
                 height: int = 12) -> None:
        super().__init__(master, fg_color="transparent")
        self._init_style()
        self.tree = ttk.Treeview(self, columns=[c[0] for c in columns],
                                 show="headings", height=height,
                                 style="Lao.Treeview", selectmode="browse")
        for cid, title, width in columns:
            self.tree.heading(cid, text=title)
            self.tree.column(cid, width=width, anchor="w", stretch=True)
        yscroll = ttk.Scrollbar(self, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=yscroll.set)
        self.tree.pack(side="left", fill="both", expand=True)
        yscroll.pack(side="right", fill="y")

    @classmethod
    def _init_style(cls) -> None:
        if cls._style_ready:
            return
        style = ttk.Style()
        try:
            style.theme_use("clam")     # consistent look on Windows and macOS
        except tk.TclError:
            pass
        style.configure("Lao.Treeview", font=tk_font(13), rowheight=30,
                        background="#ffffff", fieldbackground="#ffffff")
        style.configure("Lao.Treeview.Heading", font=tk_font(13, True),
                        background="#e8eaed", relief="flat")
        style.map("Lao.Treeview", background=[("selected", "#1f6aa5")],
                  foreground=[("selected", "#ffffff")])
        cls._style_ready = True

    def set_rows(self, rows: Sequence[Sequence[object]], iids: Optional[Sequence[str]] = None
                 ) -> None:
        self.tree.delete(*self.tree.get_children())
        for i, row in enumerate(rows):
            self.tree.insert("", "end", iid=iids[i] if iids else None, values=list(row))

    def selected_iid(self) -> Optional[str]:
        sel = self.tree.selection()
        return sel[0] if sel else None

    def selected_values(self) -> Optional[tuple]:
        iid = self.selected_iid()
        return tuple(self.tree.item(iid, "values")) if iid else None


class DateRangeBar(ctk.CTkFrame):
    """From / to date entries with quick-range buttons."""

    def __init__(self, master: tk.Misc, on_apply: Callable[[], None]) -> None:
        super().__init__(master, fg_color="transparent")
        self.from_var = tk.StringVar()
        self.to_var = tk.StringVar()
        ctk.CTkLabel(self, text="ຕັ້ງແຕ່", font=font(14)).pack(side="left", padx=(0, 4))
        ctk.CTkEntry(self, textvariable=self.from_var, width=110, font=font(14),
                     placeholder_text="YYYY-MM-DD").pack(side="left")
        ctk.CTkLabel(self, text="ເຖິງ", font=font(14)).pack(side="left", padx=(10, 4))
        ctk.CTkEntry(self, textvariable=self.to_var, width=110, font=font(14),
                     placeholder_text="YYYY-MM-DD").pack(side="left")
        for label, days in (("ມື້ນີ້", 0), ("7 ມື້", 6), ("30 ມື້", 29)):
            ctk.CTkButton(self, text=label, width=58, font=font(13), fg_color="gray50",
                          hover_color="gray35",
                          command=lambda d=days: self._quick(d, on_apply)
                          ).pack(side="left", padx=(8, 0))
        ctk.CTkButton(self, text="ທັງໝົດ", width=62, font=font(13), fg_color="gray50",
                      hover_color="gray35",
                      command=lambda: self._clear(on_apply)).pack(side="left", padx=(6, 0))

    def _quick(self, days_back: int, on_apply: Callable[[], None]) -> None:
        today = date.today()
        self.from_var.set((today - timedelta(days=days_back)).isoformat())
        self.to_var.set(today.isoformat())
        on_apply()

    def _clear(self, on_apply: Callable[[], None]) -> None:
        self.from_var.set("")
        self.to_var.set("")
        on_apply()

    def get_range(self) -> tuple[Optional[str], Optional[str]]:
        """Return validated ``(from, to)``; raises ValueError (Lao message)."""
        try:
            start, end = parse_date(self.from_var.get()), parse_date(self.to_var.get())
        except ValueError as exc:
            raise ValueError("ຮູບແບບວັນທີຕ້ອງເປັນ YYYY-MM-DD ເຊັ່ນ 2026-12-31") from exc
        if start and end and start > end:
            raise ValueError("ວັນທີເລີ່ມຕົ້ນຕ້ອງບໍ່ເກີນວັນທີສິ້ນສຸດ")
        return start, end


# --------------------------------------------------------------------------- #
# Admin screen
# --------------------------------------------------------------------------- #
class AdminScreen(Screen):
    """Login gate + tabbed management UI."""

    def __init__(self, master: tk.Misc, app) -> None:
        super().__init__(master, app)
        self.db: Database = app.db
        self.admin_name = ""
        self._failed_logins = 0
        self._locked_until = 0.0
        self._executor: Optional[ThreadPoolExecutor] = None
        self._build_login()
        self.main: Optional[ctk.CTkFrame] = None

    # ------------------------------------------------------------------ #
    # login
    # ------------------------------------------------------------------ #
    def _build_login(self) -> None:
        self.login_frame = ctk.CTkFrame(self, width=420, height=420)
        ctk.CTkLabel(self.login_frame, text="🔒 ເຂົ້າສູ່ລະບົບແອັດມິນ", font=font(26, True)
                     ).pack(pady=(30, 16), padx=40)
        self.user_var = tk.StringVar(value=config.DEFAULT_ADMIN_USERNAME)
        self.pass_var = tk.StringVar()
        ctk.CTkLabel(self.login_frame, text="ຊື່ຜູ້ໃຊ້", font=font(15), anchor="w"
                     ).pack(fill="x", padx=40)
        self.user_entry = ctk.CTkEntry(self.login_frame, textvariable=self.user_var,
                                       font=font(16), height=38)
        self.user_entry.pack(fill="x", padx=40, pady=(2, 10))
        ctk.CTkLabel(self.login_frame, text="ລະຫັດຜ່ານ", font=font(15), anchor="w"
                     ).pack(fill="x", padx=40)
        self.pass_entry = ctk.CTkEntry(self.login_frame, textvariable=self.pass_var,
                                       show="•", font=font(16), height=38)
        self.pass_entry.pack(fill="x", padx=40, pady=(2, 10))
        self.pass_entry.bind("<Return>", lambda _e: self._do_login())
        self.login_status = StatusLabel(self.login_frame, wraplength=340)
        self.login_status.pack(fill="x", padx=40, pady=4)
        self.login_btn = ctk.CTkButton(self.login_frame, text="ເຂົ້າສູ່ລະບົບ", height=42,
                                       font=font(16, True), command=self._do_login)
        self.login_btn.pack(fill="x", padx=40, pady=(6, 8))
        ctk.CTkButton(self.login_frame, text="← ກັບເມນູຫຼັກ", height=34, font=font(14),
                      fg_color="gray50", hover_color="gray35",
                      command=self.app.go_home).pack(fill="x", padx=40, pady=(0, 30))

    def _do_login(self) -> None:
        now = time.monotonic()
        if now < self._locked_until:
            wait = int(self._locked_until - now) + 1
            self.login_status.set(f"ລອງຜິດຫຼາຍຄັ້ງ ກະລຸນາລໍຖ້າອີກ {wait} ວິນາທີ", "error")
            return
        username, password = self.user_var.get().strip(), self.pass_var.get()
        if not username or not password:
            self.login_status.set("ກະລຸນາປ້ອນຊື່ຜູ້ໃຊ້ ແລະ ລະຫັດຜ່ານ", "warn")
            return
        try:
            ok = self.db.verify_admin(username, password)
        except Exception as exc:  # noqa: BLE001
            log.exception("login failed")
            self.login_status.set(f"ເກີດຂໍ້ຜິດພາດ: {exc}", "error")
            return
        if not ok:
            self._failed_logins += 1
            self.pass_var.set("")
            left = config.MAX_LOGIN_ATTEMPTS - self._failed_logins
            if left <= 0:
                self._locked_until = time.monotonic() + config.LOGIN_LOCKOUT_SEC
                self._failed_logins = 0
                self.login_status.set(
                    f"ລັອກຊົ່ວຄາວ {config.LOGIN_LOCKOUT_SEC} ວິນາທີ", "error")
            else:
                self.login_status.set(
                    f"ຊື່ຜູ້ໃຊ້ ຫຼື ລະຫັດຜ່ານບໍ່ຖືກຕ້ອງ (ເຫຼືອ {left} ຄັ້ງ)", "error")
            return
        self._failed_logins = 0
        self.admin_name = username
        self.pass_var.set("")
        self._show_main()

    # ------------------------------------------------------------------ #
    # lifecycle
    # ------------------------------------------------------------------ #
    def on_show(self) -> None:
        self._logout(silent=True)

    def on_hide(self) -> None:
        self._logout(silent=True)

    def _logout(self, silent: bool = False) -> None:
        self.admin_name = ""
        if self.main is not None:
            self.main.destroy()
            self.main = None
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None
        self.login_status.set("", "info")
        self.login_frame.place(relx=0.5, rely=0.45, anchor="center")
        if not silent:
            self.login_status.set("ອອກຈາກລະບົບແລ້ວ", "info")
        self.after(100, self.pass_entry.focus_set)

    def _show_main(self) -> None:
        self.login_frame.place_forget()
        self.main = ctk.CTkFrame(self, fg_color="transparent")
        self.main.pack(fill="both", expand=True)
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="admin")
        header = ctk.CTkFrame(self.main, fg_color="transparent")
        header.pack(fill="x", padx=20, pady=(14, 4))
        ctk.CTkButton(header, text="← ກັບເມນູຫຼັກ", width=130, font=font(14),
                      fg_color="gray50", hover_color="gray35",
                      command=self.app.go_home).pack(side="left")
        ctk.CTkLabel(header, text="ແຜງຄວບຄຸມແອັດມິນ", font=font(26, True)
                     ).pack(side="left", padx=20)
        ctk.CTkButton(header, text="ອອກຈາກລະບົບ", width=110, font=font(14),
                      fg_color=COLOR_ERROR, hover_color="#a52714",
                      command=lambda: self._logout()).pack(side="right")
        ctk.CTkLabel(header, text=f"ຜູ້ໃຊ້: {self.admin_name}", font=font(14),
                     text_color=COLOR_MUTED).pack(side="right", padx=14)

        self.warn_label = ctk.CTkLabel(self.main, text="", font=font(14, True),
                                       text_color=COLOR_ERROR)
        self.warn_label.pack(fill="x", padx=24)

        self.tabs = ctk.CTkTabview(self.main, command=self._on_tab_change)
        self.tabs.pack(fill="both", expand=True, padx=20, pady=(4, 16))
        self.tabs._segmented_button.configure(font=font(15))
        names = ("ພາບລວມ", "ຜູ້ໃຊ້", "ປະຫວັດເຂົ້າ-ອອກ", "ບັນທຶກທີ່ລົ້ມເຫຼວ", "ຕັ້ງຄ່າ")
        for n in names:
            self.tabs.add(n)
        self.dashboard = DashboardTab(self.tabs.tab(names[0]), self.db)
        self.users_tab = UsersTab(self.tabs.tab(names[1]), self.db, self.app)
        self.history_tab = HistoryTab(self.tabs.tab(names[2]), self.db)
        self.failures_tab = FailuresTab(self.tabs.tab(names[3]), self.db)
        self.settings_tab = SettingsTab(self.tabs.tab(names[4]), self.db, self)
        self._tab_map = {names[0]: self.dashboard, names[1]: self.users_tab,
                         names[2]: self.history_tab, names[3]: self.failures_tab,
                         names[4]: self.settings_tab}
        self.refresh_password_warning()
        self.tabs.set(names[0])
        self._on_tab_change()

    def refresh_password_warning(self) -> None:
        if self.db.admin_uses_default_password(self.admin_name):
            self.warn_label.configure(
                text="⚠ ຍັງໃຊ້ລະຫັດຜ່ານເລີ່ມຕົ້ນຢູ່ ກະລຸນາປ່ຽນທີ່ແຖບ “ຕັ້ງຄ່າ”")
        else:
            self.warn_label.configure(text="")

    def _on_tab_change(self) -> None:
        tab = self._tab_map.get(self.tabs.get())
        if tab is not None:
            tab.refresh()


# --------------------------------------------------------------------------- #
# Tabs
# --------------------------------------------------------------------------- #
class _Tab(ctk.CTkFrame):
    def __init__(self, master: tk.Misc, database: Database) -> None:
        super().__init__(master, fg_color="transparent")
        self.db = database
        self.pack(fill="both", expand=True)

    def refresh(self) -> None:  # pragma: no cover - overridden
        """Reload data from the database."""


class DashboardTab(_Tab):
    """Summary cards + matplotlib bar chart of check-ins per day."""

    RANGES = {"7 ມື້": 7, "14 ມື້": 14, "30 ມື້": 30}

    def __init__(self, master: tk.Misc, database: Database) -> None:
        super().__init__(master, database)
        self.cards: dict[str, ctk.CTkLabel] = {}
        row = ctk.CTkFrame(self, fg_color="transparent")
        row.pack(fill="x", pady=(4, 8))
        for key, title in (("users", "ຜູ້ໃຊ້ທັງໝົດ"), ("today", "ເຊັກອິນມື້ນີ້"),
                           ("fail", "ຄວາມພະຍາຍາມທີ່ລົ້ມເຫຼວມື້ນີ້")):
            card = ctk.CTkFrame(row, corner_radius=10)
            card.pack(side="left", expand=True, fill="x", padx=6)
            ctk.CTkLabel(card, text=title, font=font(14), text_color=COLOR_MUTED
                         ).pack(pady=(10, 0))
            self.cards[key] = ctk.CTkLabel(card, text="0", font=font(32, True),
                                           text_color=COLOR_PRIMARY)
            self.cards[key].pack(pady=(0, 10))
        ctrl = ctk.CTkFrame(self, fg_color="transparent")
        ctrl.pack(fill="x", padx=6)
        ctk.CTkLabel(ctrl, text="ຊ່ວງເວລາ:", font=font(14)).pack(side="left")
        self.range_var = tk.StringVar(value="14 ມື້")
        ctk.CTkSegmentedButton(ctrl, values=list(self.RANGES), variable=self.range_var,
                               font=font(14), command=lambda _v: self.refresh()
                               ).pack(side="left", padx=10)
        ctk.CTkButton(ctrl, text="↻ ຣີເຟຣຊ", width=90, font=font(14),
                      command=self.refresh).pack(side="right")
        self.chart_holder = ctk.CTkFrame(self, fg_color="white")
        self.chart_holder.pack(fill="both", expand=True, padx=6, pady=8)
        self._chart_canvas = None
        self._figure = None
        self._chart_error = ""

    def _ensure_chart(self) -> bool:
        if self._chart_canvas is not None:
            return True
        try:
            import matplotlib
            from matplotlib import font_manager
            from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
            from matplotlib.figure import Figure
            if config.BUNDLED_LAO_FONT.exists():
                font_manager.fontManager.addfont(str(config.BUNDLED_LAO_FONT))
                lao_name = font_manager.FontProperties(
                    fname=str(config.BUNDLED_LAO_FONT)).get_name()
                matplotlib.rcParams["font.family"] = "sans-serif"
                matplotlib.rcParams["font.sans-serif"] = [lao_name, "DejaVu Sans"]
            matplotlib.rcParams["axes.unicode_minus"] = False
            self._figure = Figure(figsize=(8, 3.6), dpi=100)
            self._chart_canvas = FigureCanvasTkAgg(self._figure, master=self.chart_holder)
            self._chart_canvas.get_tk_widget().pack(fill="both", expand=True)
            return True
        except Exception as exc:  # noqa: BLE001
            log.exception("matplotlib unavailable")
            self._chart_error = f"ສະແດງກຣາຟບໍ່ໄດ້: {exc}"
            ctk.CTkLabel(self.chart_holder, text=self._chart_error, font=font(14),
                         text_color=COLOR_ERROR).pack(pady=40)
            return False

    def refresh(self) -> None:
        self.cards["users"].configure(text=str(self.db.count_users()))
        self.cards["today"].configure(text=str(self.db.count_checkins_today()))
        self.cards["fail"].configure(text=str(self.db.count_failures_today()))
        if not self._ensure_chart():
            return
        days = self.RANGES[self.range_var.get()]
        end = date.today()
        start = end - timedelta(days=days - 1)
        data = {d: (ins, ppl) for d, ins, ppl in
                self.db.attendance_per_day(start.isoformat(), end.isoformat())}
        labels = [(start + timedelta(days=i)) for i in range(days)]
        counts = [data.get(d.isoformat(), (0, 0))[0] for d in labels]
        fig = self._figure
        fig.clear()
        ax = fig.add_subplot(111)
        bars = ax.bar([d.strftime("%d/%m") for d in labels], counts, color="#1f6aa5")
        ax.set_title("ຈຳນວນການເຊັກອິນຕໍ່ມື້")
        ax.set_xlabel("ວັນທີ")
        ax.set_ylabel("ຈຳນວນຄັ້ງ")
        ax.set_ylim(0, max(max(counts), 1) * 1.2)
        ax.yaxis.get_major_locator().set_params(integer=True)
        ax.grid(axis="y", alpha=0.3)
        if days <= 14:
            for rect, c in zip(bars, counts):
                if c:
                    ax.text(rect.get_x() + rect.get_width() / 2, c, str(c),
                            ha="center", va="bottom", fontsize=9)
        else:
            ax.tick_params(axis="x", labelrotation=60, labelsize=8)
        fig.tight_layout()
        self._chart_canvas.draw_idle()


class UsersTab(_Tab):
    """List / search / edit / delete users, view QR, privacy delete."""

    def __init__(self, master: tk.Misc, database: Database, app) -> None:
        super().__init__(master, database)
        self.app = app
        bar = ctk.CTkFrame(self, fg_color="transparent")
        bar.pack(fill="x", pady=(2, 6))
        self.search_var = tk.StringVar()
        self.search_var.trace_add("write", lambda *_: self._debounced_refresh())
        ctk.CTkEntry(bar, textvariable=self.search_var, width=300, font=font(14),
                     placeholder_text="🔍 ຄົ້ນຫາຊື່ / ເບີໂທ / ລະຫັດ").pack(side="left")
        self.count_label = ctk.CTkLabel(bar, text="", font=font(14), text_color=COLOR_MUTED)
        self.count_label.pack(side="left", padx=12)
        self.table = DataTable(self, [
            ("code", "ລະຫັດ", 110), ("name", "ຊື່ ແລະ ນາມສະກຸນ", 260),
            ("phone", "ໂທລະສັບ", 130), ("created", "ລົງທະບຽນເມື່ອ", 170),
            ("faces", "ຂໍ້ມູນໃບໜ້າ (ຊຸດ)", 130)], height=11)
        self.table.pack(fill="both", expand=True)
        self.table.tree.bind("<Double-1>", lambda _e: self._edit())
        btns = ctk.CTkFrame(self, fg_color="transparent")
        btns.pack(fill="x", pady=(8, 0))
        for text, cmd, color in (
                ("✎ ແກ້ໄຂ", self._edit, None),
                ("▦ ເບິ່ງ / ສົ່ງອອກ QR", self._view_qr, None),
                ("🗑 ລຶບຜູ້ໃຊ້", self._delete, COLOR_ERROR),
                ("⛔ ລຶບຂໍ້ມູນສ່ວນບຸກຄົນທັງໝົດ", self._delete_my_data, "#8a1c12")):
            kw = {"fg_color": color, "hover_color": "#701509"} if color else {}
            ctk.CTkButton(btns, text=text, font=font(14), command=cmd, **kw
                          ).pack(side="left", padx=(0, 8))
        self.status = StatusLabel(self, wraplength=900)
        self.status.pack(fill="x", pady=(6, 0))
        self._after_id: Optional[str] = None

    def _debounced_refresh(self) -> None:
        if self._after_id:
            self.after_cancel(self._after_id)
        self._after_id = self.after(250, self.refresh)

    def refresh(self) -> None:
        users = self.db.list_users(self.search_var.get())
        self.table.set_rows(
            [(u.user_code, u.full_name, u.phone, u.created_at,
              self.db.count_encodings(u.id)) for u in users],
            iids=[str(u.id) for u in users])
        self.count_label.configure(text=f"ທັງໝົດ {len(users)} ຄົນ")

    def _selected_user(self) -> Optional[User]:
        iid = self.table.selected_iid()
        if iid is None:
            self.status.set("ກະລຸນາເລືອກຜູ້ໃຊ້ຈາກຕາຕະລາງກ່ອນ", "warn")
            return None
        user = self.db.get_user(int(iid))
        if user is None:
            self.refresh()
        return user

    # -- edit ---------------------------------------------------------------
    def _edit(self) -> None:
        user = self._selected_user()
        if user is None:
            return
        dlg = make_dialog(self, "ແກ້ໄຂຂໍ້ມູນຜູ້ໃຊ້", 420, 330)
        ctk.CTkLabel(dlg, text=f"ແກ້ໄຂ {user.user_code}", font=font(20, True)
                     ).pack(pady=(18, 8))
        name_var, phone_var = tk.StringVar(value=user.full_name), tk.StringVar(value=user.phone)
        ctk.CTkLabel(dlg, text="ຊື່ ແລະ ນາມສະກຸນ", font=font(14), anchor="w"
                     ).pack(fill="x", padx=30)
        ctk.CTkEntry(dlg, textvariable=name_var, font=font(15), height=34
                     ).pack(fill="x", padx=30, pady=(0, 8))
        ctk.CTkLabel(dlg, text="ເບີໂທລະສັບ", font=font(14), anchor="w"
                     ).pack(fill="x", padx=30)
        ctk.CTkEntry(dlg, textvariable=phone_var, font=font(15), height=34
                     ).pack(fill="x", padx=30, pady=(0, 8))
        msg = StatusLabel(dlg, wraplength=350)
        msg.pack(fill="x", padx=30)

        def save() -> None:
            try:
                self.db.update_user(user.id, name_var.get(), phone_var.get())
            except DatabaseError as exc:
                msg.set(str(exc), "error")
                return
            dlg.destroy()
            self.refresh()
            self.status.set(f"ແກ້ໄຂຂໍ້ມູນ {user.user_code} ແລ້ວ", "success")

        ctk.CTkButton(dlg, text="ບັນທຶກ", font=font(15, True), height=38,
                      command=save).pack(fill="x", padx=30, pady=(8, 4))

    # -- QR -----------------------------------------------------------------
    def _view_qr(self) -> None:
        user = self._selected_user()
        if user is None:
            return
        gen = qr_utils.QRGenerator()
        try:
            path = gen.path_for(user.user_code)
            if not path.exists():
                path = gen.generate(user.user_code)       # regenerate if file was lost
        except qr_utils.QRError as exc:
            self.status.set(str(exc), "error")
            return
        dlg = make_dialog(self, f"QR Code {user.user_code}", 380, 560)
        img = Image.open(path).copy()
        photo = ctk.CTkImage(light_image=img, size=(300, int(300 * img.height / img.width)))
        ctk.CTkLabel(dlg, text=user.full_name, font=font(18, True)).pack(pady=(16, 0))
        ctk.CTkLabel(dlg, image=photo, text="").pack(pady=8)
        msg = StatusLabel(dlg, wraplength=330, anchor="center")

        def save_png() -> None:
            try:
                target = save_qr_png_dialog(dlg, user.user_code, path)
                if target:
                    msg.set(f"ບັນທຶກແລ້ວ: {target}", "success")
            except OSError as exc:
                msg.set(f"ບັນທຶກບໍ່ສຳເລັດ: {exc}", "error")

        def save_pdf() -> None:
            try:
                target = export_qr_pdf_dialog(dlg, user.user_code, user.full_name,
                                              user.phone, path)
                if target:
                    msg.set(f"ສົ່ງອອກ PDF ແລ້ວ: {target}", "success")
            except qr_utils.QRError as exc:
                msg.set(str(exc), "error")

        ctk.CTkButton(dlg, text="💾 ບັນທຶກຮູບ QR", font=font(15), command=save_png
                      ).pack(fill="x", padx=40, pady=3)
        ctk.CTkButton(dlg, text="📄 ສົ່ງອອກເປັນ PDF", font=font(15), command=save_pdf
                      ).pack(fill="x", padx=40, pady=3)
        msg.pack(fill="x", padx=20, pady=6)

    # -- delete ---------------------------------------------------------------
    def _delete(self) -> None:
        user = self._selected_user()
        if user is None:
            return
        if not messagebox.askyesno(
                "ຢືນຢັນການລຶບ",
                f"ລຶບຜູ້ໃຊ້ {user.full_name} ({user.user_code}) ?\n\n"
                "• ຂໍ້ມູນໃບໜ້າ ແລະ ໄຟລ໌ QR ຈະຖືກລຶບຖາວອນ\n"
                "• ປະຫວັດການເຂົ້າ-ອອກເດີມຈະຍັງຄົງຢູ່ໃນລາຍງານ",
                icon="warning", parent=self):
            return
        self.db.delete_user(user.id, purge_history=False)
        self.refresh()
        self.status.set(f"ລຶບ {user.user_code} ແລະ ຂໍ້ມູນໃບໜ້າແລ້ວ", "success")

    def _delete_my_data(self) -> None:
        user = self._selected_user()
        if user is None:
            return
        if not messagebox.askyesno(
                "ລຶບຂໍ້ມູນສ່ວນບຸກຄົນທັງໝົດ",
                f"ລຶບຂໍ້ມູນທັງໝົດຂອງ {user.full_name} ({user.user_code}) ?\n\n"
                "• ຂໍ້ມູນຜູ້ໃຊ້ ຂໍ້ມູນໃບໜ້າ ແລະ ໄຟລ໌ QR\n"
                "• ປະຫວັດການເຂົ້າ-ອອກ ແລະ ບັນທຶກຄວາມພະຍາຍາມທີ່ລົ້ມເຫຼວຂອງຜູ້ໃຊ້ນີ້\n\n"
                "ການດຳເນີນການນີ້ບໍ່ສາມາດຍ້ອນກັບໄດ້",
                icon="warning", parent=self):
            return
        self.db.delete_user(user.id, purge_history=True)
        self.refresh()
        self.status.set(f"ລຶບຂໍ້ມູນສ່ວນບຸກຄົນທັງໝົດຂອງ {user.user_code} ແລ້ວ", "success")


class HistoryTab(_Tab):
    """Attendance table with date/user filters and Excel / CSV export."""

    ALL_USERS = "ຜູ້ໃຊ້ທັງໝົດ"

    def __init__(self, master: tk.Misc, database: Database) -> None:
        super().__init__(master, database)
        self._rows: list[sqlite3.Row] = []
        bar = ctk.CTkFrame(self, fg_color="transparent")
        bar.pack(fill="x", pady=(2, 4))
        self.range = DateRangeBar(bar, self.refresh)
        self.range.pack(side="left")
        bar2 = ctk.CTkFrame(self, fg_color="transparent")
        bar2.pack(fill="x", pady=(2, 6))
        ctk.CTkLabel(bar2, text="ຜູ້ໃຊ້", font=font(14)).pack(side="left", padx=(0, 4))
        self.user_var = tk.StringVar(value=self.ALL_USERS)
        self.user_menu = ctk.CTkOptionMenu(bar2, variable=self.user_var, width=260,
                                           values=[self.ALL_USERS], font=font(14),
                                           dropdown_font=font(14),
                                           command=lambda _v: self.refresh())
        self.user_menu.pack(side="left")
        ctk.CTkButton(bar2, text="🔍 ຄົ້ນຫາ", width=90, font=font(14),
                      command=self.refresh).pack(side="left", padx=8)
        self.count_label = ctk.CTkLabel(bar2, text="", font=font(14), text_color=COLOR_MUTED)
        self.count_label.pack(side="left", padx=8)
        ctk.CTkButton(bar2, text="⬇ CSV", width=80, font=font(14),
                      command=lambda: self._export(".csv")).pack(side="right", padx=(6, 0))
        ctk.CTkButton(bar2, text="⬇ Excel (.xlsx)", width=120, font=font(14),
                      command=lambda: self._export(".xlsx")).pack(side="right")
        self.table = DataTable(self, [
            ("no", "ລຳດັບ", 70), ("code", "ລະຫັດ", 110), ("name", "ຊື່ ແລະ ນາມສະກຸນ", 270),
            ("action", "ປະເພດ", 110), ("time", "ວັນເວລາ", 190)], height=11)
        self.table.pack(fill="both", expand=True)
        self.status = StatusLabel(self, wraplength=900)
        self.status.pack(fill="x", pady=(6, 0))
        self._user_codes: dict[str, Optional[str]] = {self.ALL_USERS: None}

    def _reload_user_menu(self) -> None:
        self._user_codes = {self.ALL_USERS: None}
        for u in self.db.list_users():
            self._user_codes[f"{u.user_code} - {u.full_name}"] = u.user_code
        self.user_menu.configure(values=list(self._user_codes))
        if self.user_var.get() not in self._user_codes:
            self.user_var.set(self.ALL_USERS)

    def refresh(self) -> None:
        self._reload_user_menu()
        try:
            start, end = self.range.get_range()
        except ValueError as exc:
            self.status.set(str(exc), "error")
            return
        self._rows = self.db.query_attendance(start, end, self._user_codes[self.user_var.get()])
        self.table.set_rows([
            (i, r["user_code"], r["full_name"], ACTION_LO.get(r["action"], r["action"]),
             r["timestamp"]) for i, r in enumerate(self._rows, start=1)])
        self.count_label.configure(text=f"ພົບ {len(self._rows)} ລາຍການ")
        self.status.set("", "info")

    def _export(self, ext: str) -> None:
        if not self._rows:
            self.status.set("ບໍ່ມີຂໍ້ມູນໃຫ້ສົ່ງອອກ (ລອງປັບຕົວກອງ)", "warn")
            return
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        kind = "Excel" if ext == ".xlsx" else "CSV"
        target = filedialog.asksaveasfilename(
            parent=self, title=f"ສົ່ງອອກ {kind}", defaultextension=ext,
            initialdir=str(config.EXPORT_DIR), initialfile=f"attendance_{stamp}{ext}",
            filetypes=[(kind, f"*{ext}")])
        if not target:
            return
        try:
            export_attendance(self._rows, target)
            self.status.set(f"ສົ່ງອອກ {len(self._rows)} ລາຍການແລ້ວ: {target}", "success")
        except ExportError as exc:
            self.status.set(str(exc), "error")


class FailuresTab(_Tab):
    """Log of rejected check-in attempts."""

    def __init__(self, master: tk.Misc, database: Database) -> None:
        super().__init__(master, database)
        bar = ctk.CTkFrame(self, fg_color="transparent")
        bar.pack(fill="x", pady=(2, 6))
        self.range = DateRangeBar(bar, self.refresh)
        self.range.pack(side="left")
        ctk.CTkButton(bar, text="🗑 ລ້າງບັນທຶກ", width=110, font=font(14),
                      fg_color=COLOR_ERROR, hover_color="#a52714",
                      command=self._clear).pack(side="right")
        ctk.CTkButton(bar, text="↻ ຣີເຟຣຊ", width=90, font=font(14),
                      command=self.refresh).pack(side="right", padx=8)
        self.count_label = ctk.CTkLabel(self, text="", font=font(14), text_color=COLOR_MUTED,
                                        anchor="w")
        self.count_label.pack(fill="x")
        self.table = DataTable(self, [
            ("time", "ວັນເວລາ", 170), ("code", "ລະຫັດຜູ້ໃຊ້", 100),
            ("reason", "ສາເຫດ", 270), ("detail", "ລາຍລະອຽດ", 340)], height=11)
        self.table.pack(fill="both", expand=True)
        self.status = StatusLabel(self, wraplength=900)
        self.status.pack(fill="x", pady=(6, 0))

    def refresh(self) -> None:
        try:
            start, end = self.range.get_range()
        except ValueError as exc:
            self.status.set(str(exc), "error")
            return
        rows = self.db.query_failures(start, end)
        self.table.set_rows([(r["timestamp"], r["user_code"] or "-", r["reason"],
                              r["detail"] or "") for r in rows])
        self.count_label.configure(text=f"ທັງໝົດ {len(rows)} ລາຍການ")
        self.status.set("", "info")

    def _clear(self) -> None:
        if messagebox.askyesno("ຢືນຢັນ", "ລ້າງບັນທຶກຄວາມພະຍາຍາມທີ່ລົ້ມເຫຼວທັງໝົດ ?",
                               icon="warning", parent=self):
            self.db.clear_failures()
            self.refresh()
            self.status.set("ລ້າງບັນທຶກແລ້ວ", "success")


class SettingsTab(_Tab):
    """Liveness toggle, change password, system info."""

    def __init__(self, master: tk.Misc, database: Database, admin: AdminScreen) -> None:
        super().__init__(master, database)
        self.admin = admin
        self._busy_check = False

        box = ctk.CTkFrame(self)
        box.pack(fill="x", pady=(4, 10), padx=6)
        ctk.CTkLabel(box, text="ການກວດຈັບຄວາມມີຊີວິດ (Liveness)", font=font(18, True)
                     ).pack(anchor="w", padx=16, pady=(12, 0))
        self.live_var = tk.BooleanVar(value=self.db.get_bool(config.SETTING_LIVENESS, False))
        self.live_switch = ctk.CTkSwitch(
            box, text="ຕ້ອງກະພິບຕາ 1 ຄັ້ງລະຫວ່າງສະແກນໃບໜ້າ (MediaPipe)",
            variable=self.live_var, font=font(15), command=self._toggle_liveness)
        self.live_switch.pack(anchor="w", padx=16, pady=8)
        ctk.CTkLabel(box, text="ປ້ອງກັນການໃຊ້ຮູບຖ່າຍນິ້ງມາສະແກນ ແຕ່ບໍ່ປ້ອງກັນວິດີໂອທີ່ຫຼິ້ນຊ້ຳ",
                     font=font(13), text_color=COLOR_MUTED).pack(anchor="w", padx=16)
        self.live_status = StatusLabel(box, wraplength=800)
        self.live_status.pack(fill="x", padx=16, pady=(4, 10))

        pw = ctk.CTkFrame(self)
        pw.pack(fill="x", pady=6, padx=6)
        ctk.CTkLabel(pw, text="ປ່ຽນລະຫັດຜ່ານແອັດມິນ", font=font(18, True)
                     ).pack(anchor="w", padx=16, pady=(12, 4))
        row = ctk.CTkFrame(pw, fg_color="transparent")
        row.pack(fill="x", padx=16)
        self.old_var, self.new_var, self.new2_var = (tk.StringVar() for _ in range(3))
        for var, ph in ((self.old_var, "ລະຫັດຜ່ານເດີມ"), (self.new_var, "ລະຫັດຜ່ານໃໝ່"),
                        (self.new2_var, "ຢືນຢັນລະຫັດຜ່ານໃໝ່")):
            ctk.CTkEntry(row, textvariable=var, show="•", width=190, font=font(14),
                         placeholder_text=ph).pack(side="left", padx=(0, 8))
        ctk.CTkButton(row, text="ປ່ຽນລະຫັດຜ່ານ", font=font(14), command=self._change_pw
                      ).pack(side="left")
        self.pw_status = StatusLabel(pw, wraplength=800)
        self.pw_status.pack(fill="x", padx=16, pady=(6, 12))

        info = ctk.CTkFrame(self)
        info.pack(fill="x", pady=6, padx=6)
        ctk.CTkLabel(info, text="ຂໍ້ມູນລະບົບ", font=font(18, True)).pack(
            anchor="w", padx=16, pady=(12, 4))
        text = (f"ໂມເດລໃບໜ້າ: {config.FACE_BACKEND}   |   ຖານຂໍ້ມູນ: {config.DB_PATH}\n"
                f"ໂຟລເດີ QR: {config.QR_DIR}\nໂຟລເດີສົ່ງອອກ: {config.EXPORT_DIR}")
        ctk.CTkLabel(info, text=text, font=font(13), text_color=COLOR_MUTED,
                     justify="left", anchor="w", wraplength=850).pack(
            anchor="w", padx=16, pady=(0, 12))

    def refresh(self) -> None:
        self.live_var.set(self.db.get_bool(config.SETTING_LIVENESS, False))

    # -- liveness ---------------------------------------------------------
    def _toggle_liveness(self) -> None:
        want = self.live_var.get()
        if not want:
            self.db.set_bool(config.SETTING_LIVENESS, False)
            self.live_status.set("ປິດການກວດຈັບການກະພິບຕາແລ້ວ", "info")
            return
        if self._busy_check:
            return
        self._busy_check = True
        self.live_switch.configure(state="disabled")
        self.live_status.set("ກຳລັງກວດສອບໂມເດລ MediaPipe (ຄັ້ງທຳອິດອາດຕ້ອງດາວໂຫຼດ)...", "info")
        ex = self.admin._executor
        if ex is None:
            return
        fut = ex.submit(lambda: face_utils.BlinkDetector().update(
            np.zeros((240, 320, 3), np.uint8)))
        poll_future(self, fut, self._on_liveness_checked)

    def _on_liveness_checked(self, fut: Future) -> None:
        self._busy_check = False
        self.live_switch.configure(state="normal")
        try:
            fut.result()
        except Exception as exc:  # noqa: BLE001
            log.exception("liveness check failed")
            self.live_var.set(False)
            self.db.set_bool(config.SETTING_LIVENESS, False)
            self.live_status.set(f"ເປີດໃຊ້ງານບໍ່ໄດ້: {exc}", "error")
            return
        self.db.set_bool(config.SETTING_LIVENESS, True)
        self.live_status.set("ເປີດການກວດຈັບການກະພິບຕາແລ້ວ ✔", "success")

    # -- password -----------------------------------------------------------
    def _change_pw(self) -> None:
        if self.new_var.get() != self.new2_var.get():
            self.pw_status.set("ລະຫັດຜ່ານໃໝ່ທັງສອງຊ່ອງບໍ່ກົງກັນ", "error")
            return
        try:
            self.db.change_admin_password(self.admin.admin_name, self.old_var.get(),
                                          self.new_var.get())
        except ValidationError as exc:
            self.pw_status.set(str(exc), "error")
            return
        for v in (self.old_var, self.new_var, self.new2_var):
            v.set("")
        self.pw_status.set("ປ່ຽນລະຫັດຜ່ານຮຽບຮ້ອຍ ✔", "success")
        self.admin.refresh_password_warning()


# --------------------------------------------------------------------------- #
# Dialog helper
# --------------------------------------------------------------------------- #
def make_dialog(parent: tk.Misc, title: str, width: int, height: int) -> ctk.CTkToplevel:
    """Create a modal-ish, centred top-level window."""
    dlg = ctk.CTkToplevel(parent)
    dlg.title(title)
    top = parent.winfo_toplevel()
    x = top.winfo_rootx() + (top.winfo_width() - width) // 2
    y = top.winfo_rooty() + (top.winfo_height() - height) // 3
    dlg.geometry(f"{width}x{height}+{max(x, 0)}+{max(y, 0)}")
    dlg.resizable(False, False)
    dlg.transient(top)

    def _focus() -> None:
        try:
            dlg.lift()
            dlg.focus_force()
            dlg.grab_set()
        except tk.TclError:
            pass

    dlg.after(250, _focus)
    return dlg
