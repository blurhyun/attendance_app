"""End-to-end GUI test with a *fake camera* (no webcam needed).

Drives the real Tk screens, worker threads and a temporary database through:
registration -> check-in / check-out -> rejections -> admin panel -> exports.

Run:  python tests/e2e_gui.py            (needs a display; prints E2E PASSED)
Optional: tests/fixtures/other.jpg (a different person) enables the face-mismatch step.
"""
from __future__ import annotations

import sys
import tempfile
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="attendance_e2e_"))
config.DATA_DIR = TMP
config.DB_PATH = TMP / "app.db"          # must be patched BEFORE importing db / qr_utils
config.QR_DIR = TMP / "qrcodes"
config.EXPORT_DIR = TMP / "exports"
config.RESULT_DISPLAY_SEC = 0.6
config.FACE_TIMEOUT_SEC = 4.0
config.MIN_SECONDS_BETWEEN_SCANS = 3600     # cooldown test first, relaxed later
config.ensure_directories()

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from tkinter import messagebox  # noqa: E402

import qr_utils  # noqa: E402
import ui_common  # noqa: E402

FIX = ROOT / "tests" / "fixtures"


# --------------------------------------------------------------------------- #
# Fake camera + scenes
# --------------------------------------------------------------------------- #
def _canvas() -> np.ndarray:
    return np.full((480, 640, 3), 110, np.uint8)


def _face_scene(path: Path, scale: float) -> np.ndarray:
    img = cv2.imread(str(path))
    img = cv2.resize(img, None, fx=scale, fy=scale)
    out = _canvas()
    h, w = img.shape[:2]
    y0 = max((h - 480) // 3, 0)
    x0 = max((w - 640) // 2, 0)
    crop = img[y0:y0 + 480, x0:x0 + 640]
    out[:crop.shape[0], :crop.shape[1]] = crop
    return out


def _qr_scene(text: str) -> np.ndarray:
    import qrcode
    img = np.array(qrcode.make(text).convert("RGB"))[:, :, ::-1]
    img = cv2.resize(img, (300, 300), interpolation=cv2.INTER_NEAREST)
    out = _canvas()
    out[90:390, 170:470] = img
    return out


SCENES: dict[str, np.ndarray] = {"blank": _canvas()}
SCENE = {"name": "blank"}
STATS = {"opened": 0, "released": 0}


class FakeCamera:
    def __init__(self, *a, **k) -> None:
        self.failed = False
        self._id = 0

    def open(self) -> None:
        STATS["opened"] += 1

    def read(self):
        self._id += 1
        return SCENES[SCENE["name"]].copy(), self._id

    def release(self) -> None:
        STATS["released"] += 1


ui_common.CameraStream = FakeCamera          # screens import it through ui_common

# --------------------------------------------------------------------------- #
# Scripted driver
# --------------------------------------------------------------------------- #
import main  # noqa: E402


def run_script(app, gen, results: dict) -> None:
    state = {"pred": None, "deadline": 0.0, "wake": 0.0}
    import time

    def step() -> None:
        try:
            now = time.monotonic()
            if state["wake"] > now:
                app.after(50, step)
                return
            if state["pred"] is not None:
                if state["pred"]():
                    state["pred"] = None
                elif now > state["deadline"]:
                    raise AssertionError(f"timeout waiting for: {state['label']}")
                else:
                    app.after(50, step)
                    return
            nxt = next(gen)
            if isinstance(nxt, (int, float)):
                state["wake"] = now + nxt
            else:
                state["pred"], state["label"] = nxt, getattr(nxt, "__doc__", "") or "condition"
                state["deadline"] = now + 60
            app.after(20, step)
        except StopIteration:
            results["ok"] = True
            app.quit_app()
        except BaseException:  # noqa: BLE001
            traceback.print_exc()
            results["ok"] = False
            app.quit_app()

    app.after(300, step)


def wait(cond, label: str = ""):
    cond.__doc__ = label
    return cond


def scenario(app):
    db = app.db
    reg = app.screens["register"]
    chk = app.screens["checkin"]
    adm = app.screens["admin"]

    # ---------------------------------------------------------------- register
    SCENES["face_a"] = _face_scene(FIX / "astronaut.jpg", 1.4)
    other = FIX / "other.jpg"
    if other.exists():
        SCENES["face_b"] = _face_scene(other, 0.9)
    print("[1] registration")
    SCENE["name"] = "face_a"
    app.show("register")
    yield wait(lambda: reg._camera_ready and reg._model_ready, "reg camera+model ready")
    assert reg.capture_btn.cget("state") == "disabled", "capture must need consent"
    reg.name_var.set("ທ້າວ ສົມຊາຍ ໃຈດີ")
    reg.phone_var.set("020-5555-1234")
    reg.consent_var.set(True)
    reg._refresh_buttons()
    assert reg.capture_btn.cget("state") == "normal"
    for i in range(config.FACE_SAMPLES_REQUIRED):
        reg._on_capture()
        yield wait(lambda: not reg._busy, f"capture {i + 1} done")
        assert len(reg._encodings) == i + 1, f"capture {i + 1} failed: {reg.status.cget('text')}"
    assert reg.save_btn.cget("state") == "normal"
    reg._on_save()
    user = db.get_user_by_code("USR-0001")
    assert user and user.full_name == "ທ້າວ ສົມຊາຍ ໃຈດີ" and user.phone == "02055551234", user
    assert db.count_encodings(user.id) == 5
    assert (config.QR_DIR / "USR-0001.png").exists()
    assert not reg._encodings, "embeddings must be cleared from memory after save"
    imgs = [p for p in TMP.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".bmp"}]
    assert not imgs, f"raw photos must not be stored: {imgs}"
    SCENES["qr_ok"] = _qr_scene("USR-0001")
    SCENES["qr_bad"] = _qr_scene("HELLO-WORLD")
    SCENES["qr_unknown"] = _qr_scene("USR-0999")
    print("    registered", user.user_code)

    print("[1b] duplicate phone is refused")
    reg._new_registration()
    yield wait(lambda: reg._camera_ready and reg._model_ready, "reg ready again")
    reg.name_var.set("ຄົນອື່ນ")
    reg.phone_var.set("02055551234")
    reg.consent_var.set(True)
    reg._refresh_buttons()
    reg._on_capture()
    assert not reg._busy and not reg._encodings
    assert "ລົງທະບຽນແລ້ວ" in reg.status.cget("text"), reg.status.cget("text")
    reg.phone_var.set("12345")
    reg._on_capture()
    assert "ເບີໂທ" in reg.status.cget("text")
    app.go_home()
    assert STATS["opened"] == STATS["released"], STATS

    # ---------------------------------------------------------------- check-in
    def to_scan():
        SCENE["name"] = "blank"
        app.show("checkin")

    def result_banner() -> str:
        return chk.banner_title.cget("text")

    print("[2] check-in")
    to_scan()
    yield wait(lambda: chk.state.name == "SCAN_QR", "checkin SCAN_QR")
    SCENE["name"] = "qr_ok"
    yield wait(lambda: chk.state.name == "VERIFY_FACE", "QR accepted")
    assert chk._user.user_code == "USR-0001"
    SCENE["name"] = "face_a"
    yield wait(lambda: chk.state.name == "RESULT", "face verified")
    SCENE["name"] = "blank"
    assert "ສຳເລັດ" in result_banner() and "ເຊັກອິນ" in result_banner(), result_banner()
    rows = db.query_attendance()
    assert len(rows) == 1 and rows[0]["action"] == "IN", [dict(r) for r in rows]
    print("    IN recorded:", rows[0]["timestamp"])

    print("[2b] cooldown blocks an immediate re-scan")
    yield wait(lambda: chk.state.name == "SCAN_QR", "back to SCAN_QR")
    SCENE["name"] = "qr_ok"
    yield wait(lambda: chk.state.name == "RESULT", "cooldown result")
    SCENE["name"] = "blank"
    assert "ຊ້ຳ" in result_banner(), result_banner()
    assert len(db.query_attendance()) == 1
    config.MIN_SECONDS_BETWEEN_SCANS = 0

    print("[2c] second scan toggles to OUT")
    yield wait(lambda: chk.state.name == "SCAN_QR", "back to SCAN_QR")
    SCENE["name"] = "qr_ok"
    yield wait(lambda: chk.state.name == "VERIFY_FACE", "QR accepted 2")
    SCENE["name"] = "face_a"
    yield wait(lambda: chk.state.name == "RESULT", "face verified 2")
    SCENE["name"] = "blank"
    assert "ເຊັກເອົາ" in result_banner(), result_banner()
    assert db.query_attendance()[0]["action"] == "OUT"

    print("[3] rejections are logged (including immediate face-mismatch rejection)")
    failures_before = len(db.query_failures())
    yield wait(lambda: chk.state.name == "SCAN_QR", "back to SCAN_QR")
    SCENE["name"] = "qr_bad"
    yield wait(lambda: chk.state.name == "RESULT", "bad QR rejected")
    SCENE["name"] = "blank"
    assert "ບໍ່ຜ່ານ" in result_banner()
    yield wait(lambda: chk.state.name == "SCAN_QR", "back to SCAN_QR")
    SCENE["name"] = "qr_unknown"
    yield wait(lambda: chk.state.name == "RESULT", "unknown user rejected")
    SCENE["name"] = "blank"
    yield wait(lambda: chk.state.name == "SCAN_QR", "back to SCAN_QR")
    if "face_b" in SCENES:
        SCENE["name"] = "qr_ok"
        yield wait(lambda: chk.state.name == "VERIFY_FACE", "QR accepted (impostor)")
        SCENE["name"] = "face_b"
        yield wait(lambda: chk.state.name == "RESULT", "impostor rejected immediately")
        SCENE["name"] = "blank"
        assert chk._mismatch_frames == 1, f"expected immediate reject on 1st mismatch, got {chk._mismatch_frames}"
        assert "ບໍ່ຜ່ານ" in result_banner()
        yield wait(lambda: chk.state.name == "SCAN_QR", "back to SCAN_QR")
    SCENE["name"] = "qr_ok"
    yield wait(lambda: chk.state.name == "VERIFY_FACE", "QR accepted (no face)")
    SCENE["name"] = "blank"
    yield wait(lambda: chk.state.name == "RESULT", "no-face timeout")
    reasons = [r["reason"] for r in db.query_failures()]
    print("    failed_logs:", reasons)
    assert "QR Code ບໍ່ຖືກຕ້ອງ" in reasons and "ບໍ່ພົບຜູ້ໃຊ້ໃນລະບົບ" in reasons
    assert "ບໍ່ພົບໃບໜ້າ (ໝົດເວລາ)" in reasons
    if "face_b" in SCENES:
        assert "ໃບໜ້າບໍ່ກົງກັບເຈົ້າຂອງ QR" in reasons
    assert len(db.query_attendance()) == 2, "rejections must not create attendance"
    assert len(db.query_failures()) > failures_before

    print("[4] liveness: a static photo must NOT pass")
    db.set_bool(config.SETTING_LIVENESS, True)
    app.go_home()
    to_scan()
    yield wait(lambda: chk.state.name == "SCAN_QR", "checkin SCAN_QR (liveness)")
    SCENE["name"] = "qr_ok"
    yield wait(lambda: chk.state.name == "VERIFY_FACE", "QR accepted (liveness)")
    SCENE["name"] = "face_a"
    yield wait(lambda: chk.state.name == "RESULT", "liveness result")
    SCENE["name"] = "blank"
    assert "ບໍ່ຜ່ານ" in result_banner()
    assert "ບໍ່ພົບການກະພິບຕາ (Liveness)" in [r["reason"] for r in db.query_failures()]
    assert len(db.query_attendance()) == 2
    db.set_bool(config.SETTING_LIVENESS, False)
    app.go_home()
    assert STATS["opened"] == STATS["released"], STATS

    # ------------------------------------------------------------------- admin
    print("[5] admin")
    app.show("admin")
    adm.user_var.set("admin")
    adm.pass_var.set("wrong-password")
    adm._do_login()
    assert adm.main is None and "ບໍ່ຖືກຕ້ອງ" in adm.login_status.cget("text")
    adm.pass_var.set("admin1234")
    adm._do_login()
    assert adm.main is not None, adm.login_status.cget("text")
    yield 0.3
    assert "ລະຫັດຜ່ານເລີ່ມຕົ້ນ" in adm.warn_label.cget("text")
    # users tab
    ut = adm.users_tab
    ut.refresh()
    assert len(ut.table.tree.get_children()) == 1
    ut.search_var.set("ບໍ່ມີຄົນນີ້")
    ut.refresh()
    assert len(ut.table.tree.get_children()) == 0
    ut.search_var.set("ສົມຊາຍ")
    ut.refresh()
    assert len(ut.table.tree.get_children()) == 1
    ut.table.tree.selection_set(ut.table.tree.get_children()[0])
    db.update_user(1, "ທ້າວ ສົມຊາຍ ໃຈດີຫຼາຍ", "02055551234")
    # history + exports
    ht = adm.history_tab
    ht.refresh()
    assert len(ht._rows) == 2
    xlsx = ht._rows and __import__("admin").export_attendance(ht._rows, TMP / "exports" / "a.xlsx")
    csv = __import__("admin").export_attendance(ht._rows, TMP / "exports" / "a.csv")
    df = pd.read_excel(xlsx)
    assert list(df["ປະເພດ"]) == ["ອອກວຽກ", "ເຂົ້າວຽກ"], list(df["ປະເພດ"])
    assert "ທ້າວ ສົມຊາຍ ໃຈດີຫຼາຍ" in set(df["ຊື່ ແລະ ນາມສະກຸນ"])
    assert "ເຂົ້າວຽກ" in csv.read_text(encoding="utf-8-sig")
    ht.range.from_var.set("2999-01-01")
    ht.range.to_var.set("2999-12-31")
    ht.refresh()
    assert len(ht._rows) == 0
    ht.range.from_var.set("bad")
    ht.refresh()
    assert "YYYY-MM-DD" in ht.status.cget("text")
    # dashboard
    dash = adm.dashboard
    dash.refresh()
    assert dash._chart_canvas is not None, dash._chart_error
    assert dash.cards["users"].cget("text") == "1"
    # failures
    adm.failures_tab.refresh()
    assert adm.failures_tab.table.tree.get_children()
    # settings: liveness toggle + change password
    st = adm.settings_tab
    st.live_var.set(True)
    st._toggle_liveness()
    yield wait(lambda: not st._busy_check, "liveness check")
    assert db.get_bool(config.SETTING_LIVENESS), st.live_status.cget("text")
    st.live_var.set(False)
    st._toggle_liveness()
    assert not db.get_bool(config.SETTING_LIVENESS)
    st.old_var.set("admin1234")
    st.new_var.set("newpass99")
    st.new2_var.set("newpass99")
    st._change_pw()
    assert db.verify_admin("admin", "newpass99")
    assert adm.warn_label.cget("text") == ""
    # privacy: delete my data
    messagebox.askyesno = lambda *a, **k: True
    ut.table.tree.selection_set(ut.table.tree.get_children()[0])
    ut._delete_my_data()
    assert db.get_user(1) is None and db.count_encodings(1) == 0
    assert not db.query_attendance(user_code="USR-0001")
    assert not (config.QR_DIR / "USR-0001.png").exists()
    # leaving admin logs out
    app.go_home()
    assert adm.main is None
    assert STATS["opened"] == STATS["released"], STATS
    print("[done] camera opened/released:", STATS)


def main_test() -> int:
    app = main.App()
    results: dict = {"ok": False}
    run_script(app, scenario(app), results)
    app.mainloop()
    print("E2E PASSED" if results["ok"] else "E2E FAILED")
    return 0 if results["ok"] else 1


if __name__ == "__main__":
    sys.exit(main_test())
