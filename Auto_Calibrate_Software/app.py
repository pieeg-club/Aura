"""Aura Calibrate - PiEEG

Short per-user calibration, then live gesture recognition on the Aura wristband.
  1 Connect Aura (or Demo mode)
  2 Calibrate: hold each gesture a few times (default 5 x 6 gestures, about 3.5 min)
  3 Test: 30 prompted trials scored exactly like the Aura challenge live test (1.4 s window, macro F1)
  4 Free mode: continuous recognition with probability bars
Run: python app.py
"""
import json
import os
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from PySide6.QtCore import QRectF, Qt, QTimer, QUrl
from PySide6.QtGui import QColor, QDesktopServices, QFont, QPainter, QPainterPath
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QFrame, QGridLayout, QGroupBox,
                               QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMainWindow, QMessageBox, QPlainTextEdit,
                               QPushButton, QScrollArea, QSizePolicy, QSpinBox, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)
from sklearn.metrics import f1_score

from aura_core import AuraBLE, SampleBuffer, FS
from calib_model import GESTURES, CalibratedModel
from synthetic import SyntheticAura

APP_DIR = os.path.dirname(os.path.abspath(__file__))
USERS_DIR = os.path.join(APP_DIR, "users")
SESS_DIR = os.path.join(APP_DIR, "sessions")
BASELINE_F1 = 0.273      # best calibration-free model in the Aura challenge live test

GESTURE_TEXT = {"rest": ("REST", "relax your hand"), "fist": ("FIST", "close your hand"),
                "open": ("OPEN", "spread your fingers"), "point": ("POINT", "index finger out"),
                "pinch": ("PINCH", "thumb + index together"), "thumb-up": ("THUMB UP", "thumb up, fingers curled")}
GESTURE_EMOJI = {"rest": "\U0001F44B", "fist": "\u270A", "open": "\u270B", "point": "\u261D",
                 "pinch": "\U0001F90F", "thumb-up": "\U0001F44D"}
C_BG, C_PANEL, C_TEXT, C_DIM = "#0e1117", "#161b24", "#e8ecf3", "#8b93a7"
C_GREEN, C_RED, C_AMBER, C_BLUE, C_VIOLET = "#22c55e", "#ef4444", "#f59e0b", "#3b82f6", "#a78bfa"

READY_S, HOLD_S, FEEDBACK_S, GAP_S = 1.5, 3.0, 1.3, 0.8
CAL_WIN = (0.5, 2.9)     # part of each 3 s calibration hold used for training
TEST_WIN = (0.8, 2.2)    # same 1.4 s window as the Aura challenge live test
FREE_WIN = 1.2           # free mode: last 1.2 s, updated 10x per second

STYLE = f"""
QWidget {{ background: {C_BG}; color: {C_TEXT}; font-size: 13px; }}
QGroupBox {{ background: {C_PANEL}; border: 1px solid #262d3b; border-radius: 10px; margin-top: 14px; padding: 10px; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 12px; padding: 0 4px; color: {C_DIM}; font-weight: 600; }}
QPushButton {{ background: #232a38; border: 1px solid #323b4e; border-radius: 7px; padding: 7px 12px; }}
QPushButton:hover {{ background: #2c3547; }}
QPushButton:disabled {{ color: #59606f; }}
QPushButton#primary {{ background: {C_BLUE}; border: none; font-weight: 700; }}
QPushButton#cal {{ background: {C_VIOLET}; color: #160b33; border: none; font-weight: 700; font-size: 14px; padding: 10px; }}
QPushButton#go {{ background: {C_GREEN}; color: #06210f; border: none; font-weight: 700; font-size: 14px; padding: 10px; }}
QPushButton#stop {{ background: {C_RED}; border: none; font-weight: 700; }}
QTableWidget {{ background: {C_PANEL}; gridline-color: #262d3b; border: none; }}
QHeaderView::section {{ background: #1b2130; color: {C_DIM}; border: none; padding: 5px; font-weight: 600; }}
QLineEdit, QSpinBox, QComboBox {{ background: #1b2130; border: 1px solid #323b4e; border-radius: 6px; padding: 5px; }}
QLabel#status {{ color: {C_DIM}; }}
QLabel#big {{ font-size: 15px; font-weight: 700; }}
"""


def safe_name(s):
    s = "".join(ch if ch.isalnum() or ch in "-_ " else "_" for ch in s.strip()) or "user"
    return s.replace(" ", "_")


# ====================================================================== widgets
class EmgStrip(QWidget):
    def __init__(self, buffer):
        super().__init__()
        self.buffer = buffer
        self.setMinimumHeight(80)
        self.level = np.zeros(8); self.peak = np.ones(8) * 20

    def refresh(self):
        _, v = self.buffer.last(0.25)
        if len(v) > 10:
            rms = np.sqrt(np.mean(np.diff(v[:, 2:10], axis=0) ** 2, axis=0))
            self.level = 0.6 * self.level + 0.4 * rms
            self.peak = np.maximum(self.peak * 0.998, self.level)
        else:
            self.level *= 0.9
        self.update()

    def paintEvent(self, _):
        p = QPainter(self); p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        p.fillRect(self.rect(), QColor(C_PANEL))
        bw = (w - 150) / 8
        for i in range(8):
            x = 10 + i * bw
            frac = float(np.clip(self.level[i] / max(self.peak[i], 1e-6), 0, 1))
            p.setPen(Qt.NoPen); p.setBrush(QColor("#232a38"))
            p.drawRoundedRect(QRectF(x, 8, bw - 8, h - 30), 4, 4)
            p.setBrush(QColor(C_BLUE).lighter(100 + int(60 * frac)))
            bh = (h - 30) * frac
            p.drawRoundedRect(QRectF(x, 8 + (h - 30) - bh, bw - 8, bh), 4, 4)
            p.setPen(QColor(C_DIM)); p.setFont(QFont("Segoe UI", 8))
            p.drawText(QRectF(x, h - 20, bw - 8, 16), Qt.AlignCenter, f"ch{i + 1}")
        p.setPen(QColor(C_DIM)); p.setFont(QFont("Consolas", 10))
        p.drawText(QRectF(w - 135, 8, 130, h - 12), Qt.AlignLeft | Qt.AlignVCenter, f"EMG {self.buffer.rate():.0f} Hz")


class Stage(QWidget):
    def __init__(self):
        super().__init__()
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumSize(620, 420)
        self.mode = None; self.prompt = None; self.phase = "idle"
        self.count = ""; self.progress = ""; self.result = None; self.probs = None
        self.score_txt = ""; self.free_pred = None
        self.message = "1  Connect Aura (or tick Demo mode)\n2  Type the user's name and press Calibrate\n3  Test or Free mode"

    def paintEvent(self, _):
        p = QPainter(self); p.setRenderHint(QPainter.Antialiasing); p.setRenderHint(QPainter.TextAntialiasing)
        W, H = self.width(), self.height()
        p.fillRect(self.rect(), QColor("#05070b"))
        if self.mode == "free":
            self._free(p, W, H); return
        if self.prompt is None:
            if self.message:
                self._card(p, QRectF(W * 0.08, H * 0.3, W * 0.84, H * 0.4), self.message, 15, C_TEXT, "#000000c0")
            return
        name, hint = GESTURE_TEXT[self.prompt]
        cal = self.mode == "calib"
        top = QRectF(20, 18, W - 40, 112)
        path = QPainterPath(); path.addRoundedRect(top, 16, 16); p.fillPath(path, QColor(0, 0, 0, 170))
        p.setFont(QFont("Segoe UI Emoji", 46)); p.setPen(QColor(C_TEXT))
        p.drawText(QRectF(36, 22, 100, 100), Qt.AlignCenter, GESTURE_EMOJI[self.prompt])
        lead = {"ready": "GET READY", "hold": "HOLD", "process": "HOLD", "gap": "relax"}.get(self.phase, "")
        if cal:
            lead = "CALIBRATION  \u00b7  " + lead
        p.setFont(QFont("Segoe UI", 13, QFont.Bold)); p.setPen(QColor(C_AMBER if self.phase == "ready" else (C_VIOLET if cal else C_DIM)))
        p.drawText(QRectF(150, 28, W - 360, 22), Qt.AlignLeft, lead)
        p.setFont(QFont("Segoe UI", 38, QFont.Black)); p.setPen(QColor(C_TEXT))
        p.drawText(QRectF(148, 44, W - 360, 56), Qt.AlignLeft | Qt.AlignVCenter, name)
        p.setFont(QFont("Segoe UI", 12)); p.setPen(QColor(C_DIM))
        p.drawText(QRectF(150, 100, W - 360, 22), Qt.AlignLeft, hint)
        p.setFont(QFont("Segoe UI", 12, QFont.Bold))
        p.drawText(QRectF(W - 220, 28, 180, 22), Qt.AlignRight, self.progress)
        if self.count:
            p.setFont(QFont("Segoe UI", 44, QFont.Black)); p.setPen(QColor(C_AMBER if self.phase == "ready" else C_BLUE))
            p.drawText(QRectF(W - 220, 50, 180, 70), Qt.AlignRight | Qt.AlignVCenter, self.count)
        # big hand / hold indicator
        if self.phase in ("hold", "process") or (cal and self.phase == "gap"):
            p.setFont(QFont("Segoe UI Emoji", int(min(W, H) * 0.16)))
            p.setPen(QColor(C_TEXT if self.phase != "gap" else "#3a4152"))
            p.drawText(QRectF(0, 140, W, H - 200), Qt.AlignCenter, GESTURE_EMOJI[self.prompt])
        if self.score_txt:
            self._card(p, QRectF(W - 320, H - 70, 300, 50), self.score_txt, 15, C_TEXT, "#000000b0")
        r = self.result
        if r and self.phase == "feedback":
            ok = r["ok"]; col = QColor(C_GREEN if ok else C_RED)
            cx, cy, rad = W / 2, H / 2 + 10, min(W, H) * 0.16
            p.setPen(Qt.NoPen); c2 = QColor(col); c2.setAlpha(215); p.setBrush(c2)
            p.drawEllipse(QRectF(cx - rad, cy - rad, 2 * rad, 2 * rad))
            p.setPen(QColor("white")); p.setFont(QFont("Segoe UI", int(rad * 0.75), QFont.Black))
            p.drawText(QRectF(cx - rad, cy - rad, 2 * rad, 2 * rad), Qt.AlignCenter, "\u2713" if ok else "\u2717")
            conf = f"  ({r['probs'][r['pred']]:.0%})" if r.get("probs") else ""
            txt = f"+1{conf}" if ok else f"model said: {GESTURE_TEXT.get(r['pred'], (r['pred'],))[0]}{conf}"
            self._card(p, QRectF(cx - 260, cy + rad + 10, 520, 54), txt, 22, col.name(), "#000000c0")

    def _free(self, p, W, H):
        if not self.probs:
            self._card(p, QRectF(W * 0.15, H * 0.4, W * 0.7, 70), "waiting for data...", 16, C_DIM, "#000000c0"); return
        g = self.free_pred
        conf = self.probs[g]
        p.setFont(QFont("Segoe UI Emoji", int(min(W, H) * 0.2))); p.setPen(QColor(C_TEXT))
        p.drawText(QRectF(0, 10, W, H * 0.45), Qt.AlignCenter, GESTURE_EMOJI[g])
        p.setFont(QFont("Segoe UI", 40, QFont.Black)); p.setPen(QColor(C_GREEN if conf > 0.6 else C_AMBER))
        p.drawText(QRectF(0, H * 0.45, W, 70), Qt.AlignCenter, GESTURE_TEXT[g][0])
        p.setFont(QFont("Segoe UI", 13)); p.setPen(QColor(C_DIM))
        p.drawText(QRectF(0, H * 0.45 + 66, W, 24), Qt.AlignCenter, f"confidence {conf:.0%}   \u00b7   FREE MODE (no scoring)")
        self._bars(p, QRectF(W * 0.18, H * 0.62, W * 0.64, H * 0.34), self.probs, g)

    def _bars(self, p, rect, probs, best):
        path = QPainterPath(); path.addRoundedRect(rect, 12, 12); p.fillPath(path, QColor(0, 0, 0, 170))
        n = len(GESTURES); rh = (rect.height() - 16) / n
        for i, gname in enumerate(GESTURES):
            y = rect.top() + 8 + i * rh
            v = float(probs.get(gname, 0))
            p.setPen(QColor(C_TEXT if gname == best else C_DIM)); p.setFont(QFont("Segoe UI", 10, QFont.Bold))
            p.drawText(QRectF(rect.left() + 10, y, 90, rh), Qt.AlignLeft | Qt.AlignVCenter, GESTURE_TEXT[gname][0])
            bx = rect.left() + 100; bw = rect.width() - 160
            p.setPen(Qt.NoPen); p.setBrush(QColor("#232a38")); p.drawRoundedRect(QRectF(bx, y + rh * 0.25, bw, rh * 0.5), 3, 3)
            p.setBrush(QColor(C_GREEN if gname == best else C_BLUE)); p.drawRoundedRect(QRectF(bx, y + rh * 0.25, bw * v, rh * 0.5), 3, 3)
            p.setPen(QColor(C_DIM)); p.setFont(QFont("Segoe UI", 9))
            p.drawText(QRectF(bx + bw + 6, y, 50, rh), Qt.AlignLeft | Qt.AlignVCenter, f"{v:.0%}")

    def _card(self, p, rect, text, size, color, bg, align=Qt.AlignCenter):
        path = QPainterPath(); path.addRoundedRect(rect, 12, 12)
        p.fillPath(path, QColor(bg[:7]) if len(bg) == 7 else QColor(0, 0, 0, int(bg[7:], 16)))
        p.setPen(QColor(color)); p.setFont(QFont("Segoe UI", size, QFont.Bold))
        p.drawText(rect.adjusted(14, 0, -14, 0), align | Qt.AlignVCenter | Qt.TextWordWrap, text)


# ====================================================================== main window
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Aura Calibrate - PiEEG")
        scr = QApplication.primaryScreen().availableGeometry()
        self.resize(min(1500, int(scr.width() * 0.96)), min(900, int(scr.height() * 0.92)))
        self._q = []; self._lock = threading.Lock()
        self.buffer = SampleBuffer()
        self.ble = None; self.demo = None
        self.pool = ThreadPoolExecutor(max_workers=2)
        self.model = None; self.model_user = None
        self.mode = None; self.phase = "idle"; self.phase_t = 0.0
        self.queue = []; self.cur = None; self.pending = None
        self.trials = []; self.cal_windows = []; self.cal_labels = []
        self.last_test = None
        self.free_probs = None; self.free_next = 0.0; self.free_future = None
        self.ratios = []; self.ratio_next = 0.0
        os.makedirs(USERS_DIR, exist_ok=True); os.makedirs(SESS_DIR, exist_ok=True)
        self._build()
        self.timer = QTimer(self); self.timer.timeout.connect(self.tick); self.timer.start(40)
        self.user_changed()

    # ------------------------------------------------------------ UI
    def _build(self):
        root = QWidget(); self.setCentralWidget(root)
        lay = QHBoxLayout(root); lay.setContentsMargins(12, 12, 12, 12); lay.setSpacing(12)
        left = QVBoxLayout(); left.setSpacing(10)

        g = QGroupBox("1  Aura connection"); gl = QGridLayout(g)
        self.btn_scan = QPushButton("Scan"); self.btn_scan.clicked.connect(self.scan)
        self.cmb_dev = QComboBox(); self.cmb_dev.setMinimumWidth(170)
        self.btn_conn = QPushButton("Connect"); self.btn_conn.setObjectName("primary"); self.btn_conn.clicked.connect(self.connect_ble)
        self.chk_demo = QCheckBox("Demo mode (simulated Aura)"); self.chk_demo.toggled.connect(self.toggle_demo)
        self.lbl_conn = QLabel("not connected"); self.lbl_conn.setObjectName("status")
        gl.addWidget(self.btn_scan, 0, 0); gl.addWidget(self.cmb_dev, 0, 1); gl.addWidget(self.btn_conn, 0, 2)
        gl.addWidget(self.chk_demo, 1, 0, 1, 3); gl.addWidget(self.lbl_conn, 2, 0, 1, 3)
        left.addWidget(g)

        g = QGroupBox("2  User + calibration"); gl = QGridLayout(g)
        self.txt_user = QLineEdit("user1"); self.txt_user.editingFinished.connect(self.user_changed)
        self.spn_cal = QSpinBox(); self.spn_cal.setRange(2, 15); self.spn_cal.setValue(5)
        self.btn_cal = QPushButton("\u25B6  Calibrate (new)"); self.btn_cal.setObjectName("cal")
        self.btn_cal.clicked.connect(lambda: self.start("calib"))
        self.btn_more = QPushButton("+ Add more calibration"); self.btn_more.clicked.connect(lambda: self.start("calib_more"))
        self.lbl_model = QLabel("no model"); self.lbl_model.setWordWrap(True); self.lbl_model.setObjectName("big")
        self.lbl_match = QLabel("Signal match: -"); self.lbl_match.setWordWrap(True)
        self.lbl_match.setToolTip("Compares the live EMG with the calibration. Around 1 = same as calibration. "
                                  "Above ~2.2 the band has probably moved or the skin contact changed: recalibrate.")
        gl.addWidget(QLabel("User name"), 0, 0); gl.addWidget(self.txt_user, 0, 1)
        gl.addWidget(QLabel("Holds per gesture"), 1, 0); gl.addWidget(self.spn_cal, 1, 1)
        gl.addWidget(self.btn_cal, 2, 0, 1, 2); gl.addWidget(self.btn_more, 3, 0, 1, 2)
        gl.addWidget(self.lbl_model, 4, 0, 1, 2)
        gl.addWidget(self.lbl_match, 5, 0, 1, 2)
        left.addWidget(g)

        g = QGroupBox("3  Test + use"); gl = QGridLayout(g)
        self.spn_test = QSpinBox(); self.spn_test.setRange(1, 20); self.spn_test.setValue(5)
        self.btn_test = QPushButton("\u25B6  Test (scored, like the challenge)"); self.btn_test.setObjectName("go")
        self.btn_test.clicked.connect(lambda: self.start("test"))
        self.btn_free = QPushButton("\u25B6  Free mode (live recognition)"); self.btn_free.setObjectName("primary")
        self.btn_free.clicked.connect(lambda: self.start("free"))
        self.btn_adapt = QPushButton("Learn from last test (adds it to calibration)"); self.btn_adapt.clicked.connect(self.adapt_from_test)
        self.btn_stop = QPushButton("Stop"); self.btn_stop.setObjectName("stop"); self.btn_stop.clicked.connect(self.stop)
        gl.addWidget(QLabel("Test reps per gesture"), 0, 0); gl.addWidget(self.spn_test, 0, 1)
        gl.addWidget(self.btn_test, 1, 0, 1, 2); gl.addWidget(self.btn_free, 2, 0, 1, 2)
        gl.addWidget(self.btn_adapt, 3, 0, 1, 2); gl.addWidget(self.btn_stop, 4, 0, 1, 2)
        left.addWidget(g)
        left.addStretch(1)
        lw = QWidget(); lw.setLayout(left)
        sa = QScrollArea(); sa.setWidget(lw); sa.setWidgetResizable(True); sa.setFixedWidth(380)
        sa.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff); sa.setFrameShape(QFrame.NoFrame)
        lay.addWidget(sa)

        mid = QVBoxLayout(); mid.setSpacing(8)
        self.stage = Stage(); mid.addWidget(self.stage, 1)
        self.strip = EmgStrip(self.buffer); mid.addWidget(self.strip)
        self.lbl_status = QLabel("ready"); self.lbl_status.setObjectName("status"); self.lbl_status.setWordWrap(True)
        self.lbl_status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred); mid.addWidget(self.lbl_status)
        self.txt_log = QPlainTextEdit(); self.txt_log.setReadOnly(True); self.txt_log.setFixedHeight(100)
        self.txt_log.setStyleSheet("font-family: Consolas, monospace; font-size: 12px; background: #11151d;")
        mid.addWidget(self.txt_log)
        lay.addLayout(mid, 1)

        right = QVBoxLayout()
        g = QGroupBox("Score (this test)"); gl = QVBoxLayout(g)
        self.lbl_score = QLabel("-"); self.lbl_score.setObjectName("big"); self.lbl_score.setWordWrap(True)
        gl.addWidget(self.lbl_score)
        self.tbl = QTableWidget(len(GESTURES), 3)
        self.tbl.setHorizontalHeaderLabels(["Gesture", "Correct", "%"])
        self.tbl.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        for j in (1, 2):
            self.tbl.horizontalHeader().setSectionResizeMode(j, QHeaderView.ResizeToContents)
        self.tbl.verticalHeader().setVisible(False); self.tbl.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.tbl.setFixedHeight(230)
        gl.addWidget(self.tbl)
        gl.addWidget(QLabel("Confusion (rows = asked, columns = predicted)"))
        self.tbl_cm = QTableWidget(len(GESTURES), len(GESTURES))
        short = ["RE", "FI", "OP", "PO", "PI", "TU"]
        self.tbl_cm.setHorizontalHeaderLabels(short); self.tbl_cm.setVerticalHeaderLabels(short)
        self.tbl_cm.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.tbl_cm.setEditTriggers(QAbstractItemView.NoEditTriggers); self.tbl_cm.setFixedHeight(230)
        gl.addWidget(self.tbl_cm)
        lbl = QLabel(f"Reference: best calibration-free model in the Aura challenge live test = macro F1 {BASELINE_F1:.3f}")
        lbl.setWordWrap(True); lbl.setObjectName("status"); gl.addWidget(lbl)
        b = QPushButton("Open sessions folder"); b.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(SESS_DIR)))
        gl.addWidget(b)
        right.addWidget(g); right.addStretch(1)
        rw = QWidget(); rw.setLayout(right); rw.setFixedWidth(380)
        lay.addWidget(rw)
        self.fill_score([])

    def status(self, text):
        self.lbl_status.setText(text)
        self.txt_log.appendPlainText(time.strftime("%H:%M:%S  ") + text)

    def ui(self, fn):
        with self._lock:
            self._q.append(fn)

    def log(self, text):
        print(text, flush=True)
        self.ui(lambda: self.status(text))

    # ------------------------------------------------------------ users / model
    def user(self):
        return safe_name(self.txt_user.text())

    def user_dir(self):
        d = os.path.join(USERS_DIR, self.user()); os.makedirs(d, exist_ok=True); return d

    def user_changed(self):
        u = self.user()
        f = os.path.join(USERS_DIR, u, "model.pkl")
        self.cal_windows, self.cal_labels = self.load_cal(u)
        if os.path.exists(f):
            try:
                self.model = CalibratedModel.load(f); self.model_user = u
                self.status(f"Loaded saved calibration of '{u}'.")
            except Exception as e:
                self.model = None; self.status(f"Could not load model of '{u}': {e}")
        else:
            self.model = None
        self.show_model()

    def show_model(self):
        if self.model is None:
            self.lbl_model.setText("No calibration for this user yet.\nPress Calibrate.")
            self.lbl_model.setStyleSheet(f"color: {C_AMBER};")
        else:
            i = self.model.info
            cv = i.get("cv_accuracy")
            self.lbl_model.setText(f"Calibrated: {i['n_holds']} holds ({i['created']})\n"
                                   f"Self-check accuracy: {'-' if cv is None else f'{cv:.0%}'}")
            self.lbl_model.setStyleSheet(f"color: {C_GREEN};")

    def load_cal(self, u):
        f = os.path.join(USERS_DIR, u, "calibration.npz")
        if not os.path.exists(f):
            return [], []
        d = np.load(f, allow_pickle=True)
        return list(d["windows"]), list(d["labels"])

    def save_cal(self):
        np.savez_compressed(os.path.join(self.user_dir(), "calibration.npz"),
                            windows=np.array(self.cal_windows, dtype=object), labels=np.array(self.cal_labels))

    def train(self):
        wins, labs = list(self.cal_windows), list(self.cal_labels)
        missing = [g for g in GESTURES if labs.count(g) < 2]
        if missing:
            self.log(f"Not enough calibration for: {', '.join(missing)} (need at least 2 holds each)."); return

        def job():
            try:
                self.log(f"Training on {len(wins)} holds ...")
                m = CalibratedModel().fit(wins, labs)
                m.save(os.path.join(self.user_dir(), "model.pkl"))
                self.model, self.model_user = m, self.user()
                self.ratios = []
                self.ui(lambda: (self.lbl_match.setText("Signal match: -"), self.lbl_match.setStyleSheet("")))
                cv = m.info.get("cv_accuracy")
                self.log(f"Model ready in {m.info['train_s']} s. Self-check accuracy on calibration holds: "
                         f"{'-' if cv is None else f'{cv:.0%}'}. Now press Test or Free mode.")
                self.ui(self.show_model)
                self.ui(lambda: setattr(self.stage, "message",
                                        f"Calibration done!\nSelf-check accuracy {'-' if cv is None else f'{cv:.0%}'}\n\nPress Test (scored) or Free mode."))
            except Exception as e:
                traceback.print_exc(); self.log(f"Training failed: {e}")
        threading.Thread(target=job, daemon=True).start()

    # ------------------------------------------------------------ devices
    def scan(self):
        try:
            if self.ble is None:
                self.ble = AuraBLE(self.buffer, on_status=lambda s: self.log(f"Aura {s}"))
        except Exception as e:
            QMessageBox.warning(self, "Bluetooth not available", f"{e}\n\nRun setup.bat again."); return
        self.btn_scan.setEnabled(False); self.btn_scan.setText("Scanning...")
        self.status("Scanning Bluetooth for 8 s (Aura ON and not connected to another app)...")

        def job():
            try:
                devs = self.ble.scan(timeout=8.0)
                self.ui(lambda: self._fill_devices(devs))
            except Exception as e:
                self.log(f"Bluetooth scan failed: {e or type(e).__name__}")
            finally:
                self.ui(lambda: (self.btn_scan.setEnabled(True), self.btn_scan.setText("Scan")))
        threading.Thread(target=job, daemon=True).start()

    def _fill_devices(self, devs):
        self.cmb_dev.clear()
        for d in [d for d in devs if d["aura"]] + [d for d in devs if not d["aura"]]:
            self.cmb_dev.addItem(f"{'* ' if d['aura'] else ''}{d['name'] or '(no name)'}  {d['address']}", d["address"])
        n = sum(d["aura"] for d in devs)
        self.status(f"Scan done: {len(devs)} devices, {n} Aura (marked *).")

    def connect_ble(self):
        if self.ble is not None and self.ble.connected:
            self.ble.disconnect(); self.btn_conn.setText("Connect"); return
        addr = self.cmb_dev.currentData()
        if not addr:
            QMessageBox.information(self, "Pick a device", "Press Scan first and choose Aura (marked *)."); return
        self.btn_conn.setEnabled(False); self.status(f"Connecting to {addr} ...")

        def job():
            try:
                self.ble.connect(addr); time.sleep(2.0)
                self.log("Connected." if self.buffer.packets else "Connected, but no data yet - switch Aura off/on if it stays empty.")
                self.ui(lambda: self.btn_conn.setText("Disconnect"))
            except Exception as e:
                self.log(f"Connect failed: {e or type(e).__name__}")
            finally:
                self.ui(lambda: self.btn_conn.setEnabled(True))
        threading.Thread(target=job, daemon=True).start()

    def toggle_demo(self, on):
        if on and self.ble is not None and self.ble.connected:
            QMessageBox.information(self, "Aura is connected", "Disconnect Aura before using Demo mode.")
            self.chk_demo.blockSignals(True); self.chk_demo.setChecked(False); self.chk_demo.blockSignals(False)
            return
        if on:
            self.buffer.clear(); self.demo = SyntheticAura(self.buffer); self.demo.start()
            self.status("Demo mode: simulated Aura. Scores in demo mode mean nothing.")
        elif self.demo:
            self.demo.stop(); self.demo = None

    def source_ok(self):
        return self.demo is not None or (self.ble is not None and self.ble.connected)

    # ------------------------------------------------------------ runs
    def start(self, mode):
        if self.mode:
            return
        if not self.source_ok():
            QMessageBox.information(self, "No data", "Connect Aura first (or tick Demo mode)."); return
        rate = self.buffer.rate()
        if rate < 180:
            QMessageBox.warning(self, "Aura data rate too low",
                                f"Aura is sending only {rate:.0f} samples per second (it should be about 250).\n\n"
                                "Fix before calibrating:\n"
                                "- close the old Aura Model Tester and any browser/phone app using Aura\n"
                                "- untick Demo mode\n"
                                "- put the PC within 1-2 m of the band, no USB 3 hub / metal in between\n"
                                "- switch Aura off and on (charge it if low), then Scan + Connect again\n\n"
                                "Wait until the box at the top left shows about 250 Hz, then start.")
            return
        if mode in ("test", "free") and self.model is None:
            QMessageBox.information(self, "Calibrate first", "This user has no calibration yet. Press Calibrate."); return
        if mode == "calib":
            if self.cal_windows and QMessageBox.question(
                    self, "New calibration", f"'{self.user()}' already has {len(self.cal_windows)} calibration holds.\n"
                    "Replace them with a new calibration?") != QMessageBox.Yes:
                return
            self.cal_windows, self.cal_labels = [], []
        self.mode = mode
        self.stage.mode = "calib" if mode.startswith("calib") else mode
        self.stage.message = ""; self.stage.result = None; self.stage.score_txt = ""
        if mode == "free":
            self.free_probs = None; self.stage.probs = None
            self.status("Free mode: make any gesture. Press Stop to end."); return
        reps = self.spn_cal.value() if mode.startswith("calib") else self.spn_test.value()
        rng = np.random.default_rng()
        order = []
        for _ in range(reps):          # balanced blocks: every gesture once per block, random order
            order += list(rng.permutation(GESTURES))
        self.trials = [{"idx": i, "prompt": g} for i, g in enumerate(order)]
        self.queue = list(self.trials)
        self.done = 0
        self.session_t = time.strftime("%Y-%m-%d_%H-%M-%S")
        if mode == "test":
            self.fill_score([])
        self.next_trial()

    def stop(self):
        if self.mode:
            self.finish(stopped=True)

    def next_trial(self):
        if not self.queue:
            self.finish(); return
        self.cur = self.queue.pop(0)
        self.set_phase("ready")
        if self.demo:
            self.demo.set_gesture("rest")

    def set_phase(self, ph):
        self.phase = ph; self.phase_t = time.monotonic(); self.stage.phase = ph

    def tick(self):
        with self._lock:
            calls, self._q = self._q, []
        for fn in calls:
            try:
                fn()
            except Exception:
                traceback.print_exc()
        src = "DEMO" if self.demo else ("Aura" if self.ble and self.ble.connected else "-")
        rate = self.buffer.rate()
        self.lbl_conn.setText(f"{src}  {rate:.0f} Hz  packets {self.buffer.packets}" + ("   LOW (should be ~250)" if 0 < rate < 180 else ""))
        self.lbl_conn.setStyleSheet(f"color: {C_AMBER}; font-weight: 700;" if 0 < rate < 180 else "")
        self.strip.refresh()
        if self.mode == "free":
            self.run_free()
        elif self.mode:
            self.run_trial()
        self.stage.update()

    def run_free(self):
        now = time.monotonic()
        if self.free_future is not None and self.free_future.done():
            P = self.free_future.result(); self.free_future = None
            if P:
                if self.free_probs is None:
                    self.free_probs = P
                else:
                    self.free_probs = {g: 0.5 * self.free_probs[g] + 0.5 * P.get(g, 0) for g in GESTURES}
                self.stage.probs = self.free_probs
                self.stage.free_pred = max(self.free_probs, key=self.free_probs.get)
        if self.free_future is None and now >= self.free_next:
            self.free_next = now + 0.1
            _, v = self.buffer.segment(now - FREE_WIN, now + 1)
            if len(v) >= 0.8 * FS:
                emg = v[:, 2:10].copy()
                self.free_future = self.pool.submit(self._predict, emg)

    def _predict(self, emg):
        try:
            P = self.model.predict_proba(emg)
            if time.monotonic() >= self.ratio_next:
                self.ratio_next = time.monotonic() + 1.0
                r = self.model.signal_ratio(emg)
                if r is not None:
                    self.add_ratio(r)
            return {g: P.get(g, 0.0) for g in GESTURES}
        except Exception:
            traceback.print_exc(); return None

    def run_trial(self):
        el = time.monotonic() - self.phase_t
        t = self.cur
        self.stage.prompt = t["prompt"]
        self.stage.progress = f"{'calibration' if self.mode.startswith('calib') else 'trial'} {self.done + 1} / {len(self.trials)}"
        if self.phase == "ready":
            self.stage.count = str(int(np.ceil(READY_S - el))) if el < READY_S else ""
            self.stage.result = None
            if el >= READY_S:
                t["t_go"] = time.monotonic()
                if self.demo:
                    self.demo.set_gesture(t["prompt"])
                self.set_phase("hold")
        elif self.phase == "hold":
            self.stage.count = f"{max(0.0, HOLD_S - el):.1f}"
            if el >= HOLD_S:
                self.stage.count = ""
                self.set_phase("process")
                self.pending = self.pool.submit(self.process, t)
        elif self.phase == "process":
            if self.pending.done():
                res = self.pending.result()
                if self.demo:
                    self.demo.set_gesture("rest")
                self.done += 1
                if self.mode == "test":
                    self.stage.result = res; self.fill_score(self.trials)
                    self.set_phase("feedback")
                else:
                    self.set_phase("gap")
        elif self.phase == "feedback":
            if el >= FEEDBACK_S:
                self.set_phase("gap")
        elif self.phase == "gap":
            self.stage.result = None
            if el >= GAP_S:
                self.next_trial()

    def process(self, t):
        try:
            win = CAL_WIN if self.mode.startswith("calib") else TEST_WIN
            times, vals = self.buffer.segment(t["t_go"] + win[0], t["t_go"] + win[1])
            emg = vals[:, 2:10] if len(vals) else np.zeros((0, 8))
            t["n_rows"] = len(emg); t["emg"] = emg
            if len(emg) < 0.6 * FS * (win[1] - win[0]):
                t["skipped"] = True
                self.log(f"Trial {t['idx'] + 1}: not enough Aura data ({len(emg)} rows) - skipped.")
                return {"ok": False, "pred": "-", "probs": None}
            if self.mode.startswith("calib"):
                self.cal_windows.append(emg.astype(np.float32)); self.cal_labels.append(t["prompt"])
                return None
            P = self.model.predict_proba(emg)
            pred = max(P, key=P.get)
            t["pred"] = pred; t["probs"] = P
            r = self.model.signal_ratio(emg)
            if r is not None:
                t["ratio"] = r; self.add_ratio(r)
            return {"ok": pred == t["prompt"], "pred": pred, "probs": P}
        except Exception:
            traceback.print_exc(); t["skipped"] = True
            return {"ok": False, "pred": "ERROR", "probs": None}

    def finish(self, stopped=False):
        mode = self.mode
        self.mode = None; self.set_phase("idle")
        self.stage.prompt = None; self.stage.result = None; self.stage.mode = None
        if self.demo:
            self.demo.set_gesture("rest")
        if mode and mode.startswith("calib"):
            if not self.cal_windows:
                self.stage.message = ("No usable calibration data: Aura sent too little data.\n"
                                      "Check the Hz value at the top left (should be about 250) and calibrate again.")
                return
            self.save_cal()
            self.stage.message = f"Calibration recorded ({len(self.cal_windows)} holds). Training..."
            self.train()
        elif mode == "test":
            self.save_test(stopped)
        else:
            self.stage.message = "Stopped."

    # ------------------------------------------------------------ scoring / saving
    def scored(self, trials):
        return [t for t in trials if "pred" in t and not t.get("skipped")]

    def fill_score(self, trials):
        sc = self.scored(trials)
        y = [t["prompt"] for t in sc]; p = [t["pred"] for t in sc]
        for i, g in enumerate(GESTURES):
            n = sum(1 for a in y if a == g); c = sum(1 for a, b in zip(y, p) if a == g and b == g)
            for j, v in enumerate([GESTURE_TEXT[g][0], f"{c}/{n}", f"{c / n:.0%}" if n else "-"]):
                it = QTableWidgetItem(v)
                if j:
                    it.setTextAlignment(Qt.AlignCenter)
                self.tbl.setItem(i, j, it)
            for k, g2 in enumerate(GESTURES):
                m = sum(1 for a, b in zip(y, p) if a == g and b == g2)
                it = QTableWidgetItem(str(m) if m else ""); it.setTextAlignment(Qt.AlignCenter)
                if m:
                    it.setBackground(QColor(C_GREEN if g == g2 else C_RED).darker(250 - min(150, 30 * m)))
                self.tbl_cm.setItem(i, k, it)
        if sc:
            acc = np.mean([a == b for a, b in zip(y, p)])
            f1 = f1_score(y, p, labels=GESTURES, average="macro", zero_division=0)
            self.lbl_score.setText(f"{sum(a == b for a, b in zip(y, p))} / {len(sc)} correct  ({acc:.0%})\nMacro F1  {f1:.3f}")
            self.stage.score_txt = f"{sum(a == b for a, b in zip(y, p))} / {len(sc)} correct"
        else:
            self.lbl_score.setText("No test yet")

    def save_test(self, stopped):
        sc = self.scored(self.trials)
        if not sc:
            self.stage.message = "Stopped - nothing to save."; return
        folder = os.path.join(SESS_DIR, f"{self.session_t}_{self.user()}_test")
        os.makedirs(folder, exist_ok=True)
        rows = [{"idx": t["idx"], "prompt": t["prompt"], "pred": t.get("pred", "-"), "n_rows": t.get("n_rows", 0),
                 "signal_ratio": round(t.get("ratio", float("nan")), 3),
                 "skipped": bool(t.get("skipped")), **{f"p_{g}": round(t.get("probs", {}).get(g, 0), 4) for g in GESTURES}}
                for t in self.trials if "n_rows" in t]
        pd.DataFrame(rows).to_csv(os.path.join(folder, "trials.csv"), index=False)
        np.savez_compressed(os.path.join(folder, "windows.npz"),
                            windows=np.array([t["emg"] for t in self.trials if "emg" in t], dtype=object),
                            labels=np.array([t["prompt"] for t in self.trials if "emg" in t]))
        y = [t["prompt"] for t in sc]; p = [t["pred"] for t in sc]
        f1 = f1_score(y, p, labels=GESTURES, average="macro", zero_division=0)
        acc = float(np.mean([a == b for a, b in zip(y, p)]))
        meta = {"user": self.user(), "kind": "test", "created": self.session_t, "trials": len(sc), "accuracy": round(acc, 4),
                "macro_f1": round(float(f1), 4), "window_s": list(TEST_WIN), "model": self.model.info if self.model else None,
                "baseline_calibration_free_f1": BASELINE_F1, "stopped": stopped}
        json.dump(meta, open(os.path.join(folder, "meta.json"), "w"), indent=2)
        self.last_test = [t for t in self.trials if "emg" in t and not t.get("skipped")]
        self.stage.message = (f"{'Stopped' if stopped else 'Test done'}:  {sum(a == b for a, b in zip(y, p))} / {len(sc)} correct\n"
                              f"Macro F1 {f1:.3f}   (calibration-free best: {BASELINE_F1:.3f})\n\n"
                              "Tip: 'Learn from last test' adds these trials to the calibration.")
        self.status(f"Test saved: {folder}  -  macro F1 {f1:.3f}, accuracy {acc:.0%}")

    def adapt_from_test(self):
        if self.mode:
            return
        if not self.last_test:
            QMessageBox.information(self, "No test", "Run a Test first."); return
        n = len(self.last_test)
        for t in self.last_test:
            self.cal_windows.append(t["emg"].astype(np.float32)); self.cal_labels.append(t["prompt"])
        self.last_test = None
        self.save_cal()
        self.status(f"Added {n} test trials to the calibration of '{self.user()}' (now {len(self.cal_windows)} holds). Retraining...")
        self.train()

    def add_ratio(self, r):
        self.ratios = (self.ratios + [float(r)])[-8:]
        med = float(np.median(self.ratios))

        def show():
            if med > 2.2:
                self.lbl_match.setText(f"Signal match: CHANGED ({med:.1f})\nBand moved or contact changed? Recalibrate.")
                self.lbl_match.setStyleSheet(f"color: {C_AMBER}; font-weight: 700;")
            else:
                self.lbl_match.setText(f"Signal match: good ({med:.1f})")
                self.lbl_match.setStyleSheet(f"color: {C_GREEN};")
        self.ui(show)

    def closeEvent(self, e):
        if self.demo:
            self.demo.stop()
        if self.ble and self.ble.connected:
            self.ble.disconnect()
        e.accept()


def main():
    app = QApplication(sys.argv)
    app.setStyleSheet(STYLE)
    w = MainWindow(); w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
