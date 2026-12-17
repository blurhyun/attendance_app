"""Entry point:  ``python main.py``

Creates the window, the shared :class:`db.Database`, the four screens and a
main menu.  Switching screens always calls ``on_hide`` on the old one, which is
where cameras and worker threads are released.
"""
from __future__ import annotations

import logging
import sys
import tkinter as tk
from tkinter import messagebox
from typing import Optional

import config

config.ensure_directories()
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("attendance")

try:
    import customtkinter as ctk
except ImportError:  # pragma: no cover
    sys.exit("ບໍ່ພົບ customtkinter  ->  pip install -r requirements.txt")

from admin import AdminScreen  # noqa: E402
from checkin import CheckinScreen  # noqa: E402
from db import Database  # noqa: E402
from register import RegisterScreen  # noqa: E402
from ui_common import COLOR_MUTED, Screen, font, pick_font  # noqa: E402


class MenuScreen(Screen):
    """Main menu: register / check-in / admin / exit."""

    def __init__(self, master: tk.Misc, app: "App") -> None:
        super().__init__(master, app)
        centre = ctk.CTkFrame(self, fg_color="transparent")
        centre.place(relx=0.5, rely=0.5, anchor="center")
        ctk.CTkLabel(centre, text="ລະບົບເຊັກຊື່ດ້ວຍໃບໜ້າ + QR Code",
                     font=font(34, True)).pack(pady=(0, 4))
        ctk.CTkLabel(centre, text="Face + QR Attendance System",
                     font=font(18), text_color=COLOR_MUTED).pack(pady=(0, 36))
        buttons = (
            ("📝  ລົງທະບຽນ", "register", None),
            ("✅  ເຊັກຊື່", "checkin", "#1e8e3e"),
            ("🔒  ແອັດມິນ", "admin", "#5f6368"),
        )
        for text, target, color in buttons:
            kw = {"fg_color": color, "hover_color": "#333333"} if color else {}
            ctk.CTkButton(centre, text=text, width=360, height=64, font=font(22, True),
                          command=lambda t=target: app.show(t), **kw).pack(pady=8)
        ctk.CTkButton(centre, text="ອອກຈາກໂປຣແກຣມ", width=360, height=48,
                      font=font(18), fg_color="#d93025", hover_color="#a52714",
                      command=app.quit_app).pack(pady=(22, 0))


class App(ctk.CTk):
    """Root window and screen router."""

    def __init__(self) -> None:
        super().__init__()
        ctk.set_appearance_mode(config.APPEARANCE_MODE)
        ctk.set_default_color_theme(config.COLOR_THEME)
        pick_font(self)
        self.title(config.APP_TITLE)
        w, h = config.APP_SIZE
        self.geometry(f"{w}x{h}")
        self.minsize(*config.APP_MIN_SIZE)
        self.db = Database()

        self.screens: dict[str, Screen] = {
            "menu": MenuScreen(self, self),
            "register": RegisterScreen(self, self),
            "checkin": CheckinScreen(self, self),
            "admin": AdminScreen(self, self),
        }
        self._current: Optional[str] = None
        self.protocol("WM_DELETE_WINDOW", self.quit_app)
        self.show("menu")

    # ------------------------------------------------------------------ #
    def show(self, name: str) -> None:
        """Hide the current screen (releasing its resources) and show ``name``."""
        if self._current is not None:
            old = self.screens[self._current]
            try:
                old.on_hide()
            except Exception:  # noqa: BLE001 - never block navigation
                log.exception("on_hide failed for %s", self._current)
            old.pack_forget()
        self._current = name
        screen = self.screens[name]
        screen.pack(fill="both", expand=True)
        try:
            screen.on_show()
        except Exception:  # noqa: BLE001
            log.exception("on_show failed for %s", name)
            messagebox.showerror("ຂໍ້ຜິດພາດ", f"ເປີດໜ້າ {name} ບໍ່ສຳເລັດ ເບິ່ງ log ໃນໜ້າຕ່າງຄຳສັ່ງ")

    def go_home(self) -> None:
        self.show("menu")

    def quit_app(self) -> None:
        """Release camera/threads and close the window."""
        if self._current is not None:
            try:
                self.screens[self._current].on_hide()
            except Exception:  # noqa: BLE001
                log.exception("on_hide failed during shutdown")
        self.destroy()


def main() -> None:
    try:
        App().mainloop()
    except Exception:  # noqa: BLE001
        log.exception("fatal error")
        raise


if __name__ == "__main__":
    main()
