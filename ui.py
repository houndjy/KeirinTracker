from datetime import datetime
import json
import os
from pathlib import Path
import sys
import time
# Fix WinError 1114: Import AI libraries (PyTorch/Ultralytics) BEFORE PyQt6 on Windows
from ultralytics import YOLO  # type: ignore
import cv2  # type: ignore
import numpy as np  # type: ignore

from PyQt6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel,
    QLineEdit, QPushButton, QButtonGroup, QStackedWidget, QFileDialog,
    QScrollArea, QFrame, QMenu, QComboBox, QSlider, QDialog, QSpinBox,
    QMessageBox, QPlainTextEdit
)  # type: ignore
from PyQt6.QtCore import Qt, QTimer, QPointF, QRectF  # type: ignore
from PyQt6.QtGui import (
    QColor, QGuiApplication, QImage, QPainter, QLinearGradient, QRadialGradient, QAction
)  # type: ignore

BASE_DIR = Path(__file__).resolve().parent
SETTINGS_PATH = BASE_DIR / "settings.json"


def load_app_settings() -> dict:
    if SETTINGS_PATH.exists():
        try:
            data = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {}


def save_app_settings(data: dict):
    try:
        SETTINGS_PATH.write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception:
        pass

from tracking import (
    TrackingThread, VideoExportWorker, process_team_data, scan_capture_devices
)  # type: ignore
from renderer import Renderer, KEIRIN_COLORS, DEFAULT_FONT  # type: ignore
from race_data import (
    RaceLineupManager, ApiFetchWorker, KcycleFetchWorker,
    PLAYER_CLASS_IDS, normalize_players_dict,
    parse_kcycle_pasted_text, summarize_shared_training_grounds,
)  # type: ignore
from broadcast_output import AlphaStreamSender  # type: ignore


SAMPLE_PREVIEW_IMAGE = "268E923A-EBAC-40DD-A5E6-DBA81CCCAC56_1_101_o.jpeg"

# macOS hardware ANSI virtual keycodes so shortcuts work regardless of Korean/English IME
MAC_VK_MAP = {
    0:  "A",  # kVK_ANSI_A (Spurt toggle)
    46: "M",  # kVK_ANSI_M
    17: "T",  # kVK_ANSI_T
    5:  "G",  # kVK_ANSI_G
    4:  "H",  # kVK_ANSI_H
    35: "P",  # kVK_ANSI_P (Preview toggle)
    40: "K",  # kVK_ANSI_K (Skyline Rail toggle)
    1:  "S",  # kVK_ANSI_S (Stabilize strength toggle)
    11: "B",  # kVK_ANSI_B (Debug BBox Preview-only toggle)
    15: "R",  # kVK_ANSI_R
    7:  "X",  # kVK_ANSI_X
}

MAC_NUM_VK_MAP = {
    29: "0", 18: "1", 19: "2", 20: "3", 21: "4", 23: "5", 22: "6", 26: "7",
}

QT_KEY_MAP = {
    Qt.Key.Key_A: "A",
    Qt.Key.Key_B: "B",
    Qt.Key.Key_K: "K",
    Qt.Key.Key_M: "M",
    Qt.Key.Key_T: "T",
    Qt.Key.Key_G: "G",
    Qt.Key.Key_H: "H",
    Qt.Key.Key_P: "P",
    Qt.Key.Key_S: "S",
    Qt.Key.Key_R: "R",
    Qt.Key.Key_X: "X",
}

# DESIGN.md (Atmospheric Glass) Global QSS
ATMOSPHERIC_QSS = f"""
QWidget {{
    color: #dae2fd;
    font-family: "{DEFAULT_FONT}", "Inter", sans-serif;
}}

QLabel#TitleLabel {{
    color: #ffffff;
    font-size: 28px;
    font-weight: 600;
}}

QLabel#SubtitleLabel {{
    color: #c4c7c8;
    font-size: 14px;
    font-weight: 400;
}}

QLabel#SectionLabel {{
    color: #dae2fd;
    font-size: 13px;
    font-weight: 600;
}}

QLabel#DockHeader {{
    color: #c4c7c8;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.8px;
}}

QFrame#DockPanel {{
    background-color: rgba(19, 27, 46, 0.88);
    border: 1px solid rgba(255, 255, 255, 0.14);
    border-radius: 16px;
}}

QPushButton#GlassCardBtn {{
    background-color: rgba(255, 255, 255, 0.08);
    border: 1px solid rgba(255, 255, 255, 0.18);
    border-radius: 20px;
    color: #ffffff;
    font-size: 17px;
    font-weight: 600;
    padding: 24px;
    text-align: center;
}}
QPushButton#GlassCardBtn:hover {{
    background-color: rgba(255, 255, 255, 0.16);
    border: 1px solid rgba(173, 201, 235, 0.65);
}}
QPushButton#GlassCardBtn:pressed {{
    background-color: rgba(255, 255, 255, 0.22);
}}

QPushButton#PrimaryBtn {{
    background-color: #ffffff;
    color: #2f3131;
    border: none;
    border-radius: 22px;
    font-size: 14px;
    font-weight: 700;
    padding: 0 24px;
    min-height: 44px;
}}
QPushButton#PrimaryBtn:hover {{
    background-color: #c6c6c7;
}}

QPushButton#GhostBtn {{
    background-color: rgba(255, 255, 255, 0.06);
    color: #ffffff;
    border: 1px solid rgba(255, 255, 255, 0.16);
    border-radius: 20px;
    font-size: 13px;
    font-weight: 600;
    padding: 0 18px;
    min-height: 40px;
}}
QPushButton#GhostBtn:hover {{
    background-color: rgba(255, 255, 255, 0.14);
    border: 1px solid rgba(255, 255, 255, 0.30);
}}

QPushButton#DangerBtn {{
    background-color: rgba(147, 0, 10, 0.45);
    color: #ffb4ab;
    border: 1px solid rgba(255, 180, 171, 0.35);
    border-radius: 14px;
    font-size: 13px;
    font-weight: 600;
    min-height: 38px;
}}
QPushButton#DangerBtn:hover {{
    background-color: rgba(147, 0, 10, 0.72);
    color: #ffffff;
}}

QPushButton#ToggleBtn {{
    background-color: rgba(255, 255, 255, 0.06);
    color: #c4c7c8;
    border: 1px solid rgba(255, 255, 255, 0.14);
    border-radius: 12px;
    font-size: 12px;
    font-weight: 600;
    min-height: 36px;
    padding: 0 10px;
}}
QPushButton#ToggleBtn:hover {{
    background-color: rgba(255, 255, 255, 0.12);
    color: #ffffff;
}}
QPushButton#ToggleBtn:checked {{
    background-color: rgba(173, 201, 235, 0.24);
    color: #ffffff;
    border: 1px solid rgba(173, 201, 235, 0.75);
}}

QPushButton#SmallLinkBtn {{
    background: transparent;
    border: none;
    color: #adc9eb;
    font-size: 12px;
    font-weight: 600;
    padding: 4px 8px;
}}
QPushButton#SmallLinkBtn:hover {{
    color: #ffffff;
}}

QFrame#SegmentedBar {{
    background-color: rgba(255, 255, 255, 0.07);
    border: 1px solid rgba(255, 255, 255, 0.16);
    border-radius: 14px;
}}

QPushButton[segment="true"] {{
    background-color: transparent;
    color: #c4c7c8;
    border: none;
    border-radius: 10px;
    font-size: 12px;
    font-weight: 600;
    padding: 8px 10px;
}}
QPushButton[segment="true"]:hover {{
    color: #ffffff;
    background-color: rgba(255, 255, 255, 0.07);
}}
QPushButton[segment="true"]:checked {{
    background-color: rgba(255, 255, 255, 0.20);
    color: #ffffff;
    border: 1px solid rgba(255, 255, 255, 0.28);
}}

QLineEdit {{
    background-color: rgba(255, 255, 255, 0.09);
    color: #ffffff;
    border: 1px solid rgba(255, 255, 255, 0.16);
    border-radius: 14px;
    padding: 0 14px;
    min-height: 42px;
    font-size: 14px;
}}
QLineEdit:focus {{
    background-color: rgba(255, 255, 255, 0.14);
    border: 1px solid #adc9eb;
}}

QComboBox {{
    background-color: rgba(255, 255, 255, 0.09);
    color: #ffffff;
    border: 1px solid rgba(255, 255, 255, 0.18);
    border-radius: 12px;
    padding: 6px 12px;
    min-height: 36px;
    font-size: 13px;
}}
QComboBox::drop-down {{
    border: none;
    width: 24px;
}}
QComboBox QAbstractItemView {{
    background-color: #131b2e;
    color: #dae2fd;
    border: 1px solid rgba(255, 255, 255, 0.20);
    selection-background-color: rgba(173, 201, 235, 0.30);
}}

QSlider::groove:horizontal {{
    height: 6px;
    background: rgba(255, 255, 255, 0.14);
    border-radius: 3px;
}}
QSlider::sub-page:horizontal {{
    background: #adc9eb;
    border-radius: 3px;
}}
QSlider::handle:horizontal {{
    background: #ffffff;
    width: 14px;
    height: 14px;
    margin: -4px 0;
    border-radius: 7px;
}}

QMenu {{
    background-color: #131b2e;
    color: #dae2fd;
    border: 1px solid rgba(255, 255, 255, 0.20);
    border-radius: 12px;
    padding: 6px;
}}
QMenu::item {{
    padding: 8px 20px;
    border-radius: 8px;
    font-size: 13px;
}}
QMenu::item:selected {{
    background-color: rgba(173, 201, 235, 0.25);
    color: #ffffff;
}}
QMenu::separator {{
    height: 1px;
    background: rgba(255, 255, 255, 0.12);
    margin: 4px 10px;
}}

QScrollArea {{
    background: transparent;
    border: none;
}}
QScrollArea > QWidget > QWidget {{
    background: transparent;
}}
QScrollBar:vertical {{
    background: rgba(255, 255, 255, 0.04);
    width: 8px;
    border-radius: 4px;
}}
QScrollBar::handle:vertical {{
    background: rgba(255, 255, 255, 0.22);
    border-radius: 4px;
    min-height: 28px;
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0px;
}}
"""


def resolve_shortcut_char(event):
    """Resolve letter shortcut regardless of Korean/English IME on macOS and Windows."""
    vk = event.nativeVirtualKey()
    if sys.platform == "darwin":
        if vk in MAC_VK_MAP:
            return MAC_VK_MAP[vk]
    elif sys.platform == "win32":
        if 0x41 <= vk <= 0x5A:
            return chr(vk)
    return QT_KEY_MAP.get(event.key())


def resolve_number_shortcut(event):
    """Resolve digits 0-7 regardless of Korean/English IME on macOS and Windows."""
    key = event.key()
    if Qt.Key.Key_0 <= key <= Qt.Key.Key_7:
        return str(key - Qt.Key.Key_0)
    vk = event.nativeVirtualKey()
    if sys.platform == "win32":
        if 0x30 <= vk <= 0x37:
            return chr(vk)
        if 0x60 <= vk <= 0x67:
            return str(vk - 0x60)
    elif sys.platform == "darwin":
        if vk in MAC_NUM_VK_MAP:
            return MAC_NUM_VK_MAP[vk]
    return None


class VideoWidget(QWidget):
    """Shared video + Broadcast overlay canvas (used by both Program Output and OBS Preview)."""

    def __init__(self, is_preview=False, parent=None):
        super().__init__(parent)
        self.is_preview = is_preview
        self.preview_enabled = True
        self.image = QImage()
        self.bboxes = {}
        self.opacities = {}
        self.telemetry = {}
        self.debug_boxes = []
        self.confused_pair = None
        self.renderer = None
        self.ui_state = {}
        if is_preview:
            self.setStyleSheet("background-color: #060e20;")

    def bind(self, renderer: Renderer, ui_state: dict):
        self.renderer = renderer
        self.ui_state = ui_state

    def update_frame(
        self,
        qimage: QImage,
        bboxes: dict,
        opacities: dict,
        telemetry: dict = None,
        debug_boxes: list = None,
        confused_pair: tuple = None,
    ):
        self.bboxes = bboxes
        self.opacities = opacities
        self.telemetry = telemetry or {}
        self.debug_boxes = debug_boxes if (self.is_preview and debug_boxes) else []
        self.confused_pair = confused_pair if self.is_preview else None
        if not self.is_preview or self.preview_enabled:
            self.image = qimage
            self.update()

    def set_preview_enabled(self, enabled: bool):
        self.preview_enabled = enabled
        self.update()

    def _draw_checkerboard(self, painter: QPainter):
        tile = 16
        c1, c2 = QColor(18, 24, 38), QColor(28, 36, 54)
        w, h = self.width(), self.height()
        for y in range(0, h, tile):
            for x in range(0, w, tile):
                painter.fillRect(x, y, tile, tile, c1 if ((x // tile + y // tile) % 2 == 0) else c2)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

        if self.is_preview and not self.preview_enabled:
            painter.fillRect(self.rect(), QColor(6, 14, 32))
            painter.setPen(QColor(196, 199, 200))
            painter.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                "미리보기 비활성화됨\n\n우클릭하여 '미리보기 활성화'를 선택하세요",
            )
            return

        bg_mode = self.ui_state.get("bg_mode", "video")
        if bg_mode == "chroma":
            painter.fillRect(self.rect(), QColor(0, 177, 64))
        elif bg_mode == "alpha":
            if self.is_preview:
                self._draw_checkerboard(painter)
            else:
                painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
                painter.fillRect(self.rect(), Qt.GlobalColor.transparent)
                painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
        else:
            painter.fillRect(self.rect(), QColor(6, 14, 32))

        if self.image.isNull():
            if bg_mode != "alpha" or self.is_preview:
                painter.setPen(QColor(142, 145, 146))
                painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "영상 신호 대기 중...")
            return

        img_w = self.image.width()
        img_h = self.image.height()
        if img_w <= 0 or img_h <= 0:
            return

        # Compute KeepAspectRatio rect directly without allocating a CPU-scaled QImage every frame
        ratio = min(self.width() / float(img_w), self.height() / float(img_h))
        draw_w = max(1, int(round(img_w * ratio)))
        draw_h = max(1, int(round(img_h * ratio)))
        x_offset = int((self.width() - draw_w) / 2)
        y_offset = int((self.height() - draw_h) / 2)
        target_rect = QRectF(x_offset, y_offset, draw_w, draw_h)

        if bg_mode == "video":
            painter.drawImage(target_rect, self.image)

        if self.renderer:
            scale_x = draw_w / float(img_w)
            scale_y = draw_h / float(img_h)
            self.renderer.draw_on_painter(
                painter=painter,
                canvas_w=self.width(),
                canvas_h=self.height(),
                scale_x=scale_x,
                scale_y=scale_y,
                x_offset=x_offset,
                y_offset=y_offset,
                bboxes=self.bboxes,
                opacities=self.opacities,
                ui_state=self.ui_state,
                telemetry=self.telemetry,
                video_w=draw_w,
                video_h=draw_h,
                is_preview=self.is_preview,
                debug_boxes=self.debug_boxes,
                confused_pair=self.confused_pair,
            )


class ApiImportDialog(QDialog):
    """Modal dialog for fetching KSPO (국민체육진흥공단) Keirin race lineup via data.go.kr API."""

    def __init__(self, parent=None, default_key="", default_date="", default_race_no=1):
        super().__init__(parent)
        self.setWindowTitle("공공데이터포털 경륜 출주표 불러오기")
        self.setFixedWidth(440)
        self.setStyleSheet(ATMOSPHERIC_QSS + "QDialog { background-color: #0b1326; }")
        self.fetched_race = None
        self._worker = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(12)

        lbl_title = QLabel("경륜 출주표 Open API 연동")
        lbl_title.setStyleSheet("color: #ffffff; font-size: 18px; font-weight: 700;")
        lbl_desc = QLabel("공공데이터포털(data.go.kr) 국민체육진흥공단 경륜-출주표 인증키를 입력하세요.")
        lbl_desc.setWordWrap(True)
        lbl_desc.setObjectName("SubtitleLabel")
        layout.addWidget(lbl_title)
        layout.addWidget(lbl_desc)

        self.input_key = QLineEdit(default_key or os.environ.get("KSPO_API_KEY", ""))
        self.input_key.setPlaceholderText("Service Key (또는 환경변수 KSPO_API_KEY)")
        layout.addWidget(QLabel("인증키 (Service Key)"))
        layout.addWidget(self.input_key)

        row = QHBoxLayout()
        row.setSpacing(10)
        from datetime import date as _date
        self.input_date = QLineEdit(default_date or _date.today().strftime("%Y%m%d"))
        self.input_date.setPlaceholderText("YYYYMMDD")
        self.input_race_no = QSpinBox()
        self.input_race_no.setRange(1, 20)
        self.input_race_no.setValue(int(default_race_no))
        self.input_race_no.setStyleSheet(
            "QSpinBox { background-color: rgba(255,255,255,0.09); color: #ffffff;"
            "border: 1px solid rgba(255,255,255,0.16); border-radius: 12px; padding: 6px 10px; min-height: 36px; }"
        )
        row.addWidget(QLabel("경주일자:"))
        row.addWidget(self.input_date, 2)
        row.addWidget(QLabel("경주번호:"))
        row.addWidget(self.input_race_no, 1)
        layout.addLayout(row)

        self.lbl_msg = QLabel("")
        self.lbl_msg.setWordWrap(True)
        self.lbl_msg.setStyleSheet("color: #adc9eb; font-size: 12px;")
        layout.addWidget(self.lbl_msg)

        btns = QHBoxLayout()
        btn_cancel = QPushButton("취소")
        btn_cancel.setObjectName("GhostBtn")
        btn_cancel.clicked.connect(self.reject)
        self.btn_fetch = QPushButton("출주표 불러오기")
        self.btn_fetch.setObjectName("PrimaryBtn")
        self.btn_fetch.clicked.connect(self._start_fetch)
        btns.addWidget(btn_cancel)
        btns.addStretch()
        btns.addWidget(self.btn_fetch)
        layout.addLayout(btns)

    def _start_fetch(self):
        self.btn_fetch.setEnabled(False)
        self.lbl_msg.setStyleSheet("color: #adc9eb; font-size: 12px;")
        self.lbl_msg.setText("공공데이터포털에서 출주표를 조회하는 중...")
        self._worker = ApiFetchWorker(
            self.input_key.text().strip(),
            self.input_date.text().strip(),
            self.input_race_no.value(),
        )
        self._worker.fetched.connect(self._on_fetched)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _on_fetched(self, race: dict):
        self.fetched_race = race
        self.accept()

    def _on_failed(self, err: str):
        self.btn_fetch.setEnabled(True)
        self.lbl_msg.setStyleSheet("color: #ffb4ab; font-size: 12px;")
        self.lbl_msg.setText(f"조회 실패: {err}")

    def closeEvent(self, event):
        if self._worker is not None and self._worker.isRunning():
            try:
                self._worker.fetched.disconnect()
                self._worker.failed.disconnect()
            except Exception:
                pass
            self._worker.setParent(None)
            self._worker.finished.connect(self._worker.deleteLater)
        super().closeEvent(event)


def _format_alliance_summary(players_dict: dict) -> str:
    shared = summarize_shared_training_grounds(players_dict or {})
    if not shared:
        return "동일 훈련지 연대 없음 (전원 단독/개인)"
    parts = [f"{tg} ({'·'.join(nums)}번)" for tg, nums in shared]
    return "동일 훈련지 감지: " + "  |  ".join(parts)


class KcycleImportDialog(QDialog):
    """Fetch all daily races (1~16R+) directly from kcycle.or.kr/race/card/decision."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("kcycle.or.kr 확정출주표 자동 불러오기")
        self.resize(560, 340)
        self.setStyleSheet(ATMOSPHERIC_QSS + "QDialog { background-color: #0b1326; }")
        self.fetched_races = []
        self.selected_index = 0
        self._worker = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 22, 24, 20)
        layout.setSpacing(12)

        lbl_title = QLabel("확정출주표 자동 불러오기 (kcycle.or.kr)")
        lbl_title.setStyleSheet("color: #ffffff; font-size: 18px; font-weight: 700;")
        lbl_desc = QLabel(
            "오늘 확정출주표 전체 경주(선수명·훈련지·등급·전법)를 한 번에 불러옵니다. "
            "불러온 뒤 시작 경주를 선택하면 Ctrl+R 또는 ◀/▶ 버튼으로 경주를 즉시 전환할 수 있습니다."
        )
        lbl_desc.setWordWrap(True)
        lbl_desc.setObjectName("SubtitleLabel")
        layout.addWidget(lbl_title)
        layout.addWidget(lbl_desc)

        self.lbl_status = QLabel("kcycle.or.kr에서 오늘 출주표를 불러오는 중...")
        self.lbl_status.setWordWrap(True)
        self.lbl_status.setStyleSheet("color: #adc9eb; font-size: 12px; font-weight: 600;")
        layout.addWidget(self.lbl_status)

        self.race_combo = QComboBox()
        self.race_combo.setEnabled(False)
        self.race_combo.currentIndexChanged.connect(self._on_race_selected)
        layout.addWidget(QLabel("시작 경주 선택"))
        layout.addWidget(self.race_combo)

        self.lbl_preview = QLabel("")
        self.lbl_preview.setWordWrap(True)
        self.lbl_preview.setStyleSheet(
            "color: #dae2fd; background-color: rgba(255,255,255,0.06);"
            "border: 1px solid rgba(255,255,255,0.12); border-radius: 12px; padding: 10px; font-size: 12px;"
        )
        layout.addWidget(self.lbl_preview)

        btns = QHBoxLayout()
        btn_cancel = QPushButton("취소")
        btn_cancel.setObjectName("GhostBtn")
        btn_cancel.clicked.connect(self.reject)

        self.btn_retry = QPushButton("다시 조회")
        self.btn_retry.setObjectName("GhostBtn")
        self.btn_retry.clicked.connect(self._start_fetch)

        self.btn_apply = QPushButton("전체 경주 적용")
        self.btn_apply.setObjectName("PrimaryBtn")
        self.btn_apply.setEnabled(False)
        self.btn_apply.clicked.connect(self._apply_selection)

        btns.addWidget(btn_cancel)
        btns.addWidget(self.btn_retry)
        btns.addStretch()
        btns.addWidget(self.btn_apply)
        layout.addLayout(btns)

        self._start_fetch()

    def _start_fetch(self):
        self.btn_retry.setEnabled(False)
        self.btn_apply.setEnabled(False)
        self.race_combo.setEnabled(False)
        self.race_combo.clear()
        self.lbl_status.setStyleSheet("color: #adc9eb; font-size: 12px; font-weight: 600;")
        self.lbl_status.setText("kcycle.or.kr 확정출주표 불러오는 중...")
        self._worker = KcycleFetchWorker()
        self._worker.fetched.connect(self._on_fetched)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _on_fetched(self, races: list):
        self.fetched_races = races
        self.btn_retry.setEnabled(True)
        self.race_combo.clear()
        for r in races:
            shared = summarize_shared_training_grounds(r.get("players", {}))
            tag = f"  ·  연대: {', '.join(tg for tg, _ in shared)}" if shared else ""
            self.race_combo.addItem(f"{r.get('title', '경주')}{tag}")
        self.race_combo.setEnabled(True)
        self.btn_apply.setEnabled(True)
        self.lbl_status.setStyleSheet("color: #86efac; font-size: 12px; font-weight: 600;")
        self.lbl_status.setText(f"총 {len(races)}개 경주를 성공적으로 불러왔습니다.")
        self._on_race_selected(0)

    def _on_failed(self, err: str):
        self.btn_retry.setEnabled(True)
        self.lbl_status.setStyleSheet("color: #ffb4ab; font-size: 12px; font-weight: 600;")
        self.lbl_status.setText(f"불러오기 실패: {err}")

    def _on_race_selected(self, idx: int):
        if 0 <= idx < len(self.fetched_races):
            self.selected_index = idx
            r = self.fetched_races[idx]
            players = r.get("players", {})
            lines = []
            for p_id in PLAYER_CLASS_IDS:
                if p_id in players:
                    num = p_id.split("_")[0]
                    p = players[p_id]
                    lines.append(f"{num} {p['text1']}({p['team_name']})")
            summary = _format_alliance_summary(players)
            self.lbl_preview.setText("  ·  ".join(lines) + f"\n{summary}")

    def _apply_selection(self):
        self.selected_index = max(0, self.race_combo.currentIndex())
        self.accept()

    def closeEvent(self, event):
        if self._worker is not None and self._worker.isRunning():
            try:
                self._worker.fetched.disconnect()
                self._worker.failed.disconnect()
            except Exception:
                pass
            self._worker.setParent(None)
            self._worker.finished.connect(self._worker.deleteLater)
        super().closeEvent(event)


class PasteLineupDialog(QDialog):
    """Parse raw copy-pasted race card text from kcycle.or.kr."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("출주표 텍스트 붙여넣기")
        self.resize(580, 420)
        self.setStyleSheet(ATMOSPHERIC_QSS + "QDialog { background-color: #0b1326; }")
        self.parsed_races = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 22, 24, 20)
        layout.setSpacing(12)

        lbl_title = QLabel("출주표 텍스트 붙여넣기")
        lbl_title.setStyleSheet("color: #ffffff; font-size: 18px; font-weight: 700;")
        lbl_desc = QLabel("kcycle.or.kr 확정출주표의 경주 내용을 그대로 복사해 붙여넣으면 1~7번 선수와 훈련지를 자동 추출합니다.")
        lbl_desc.setWordWrap(True)
        lbl_desc.setObjectName("SubtitleLabel")
        layout.addWidget(lbl_title)
        layout.addWidget(lbl_desc)

        self.text_edit = QPlainTextEdit()
        self.text_edit.setPlaceholderText("여기에 kcycle.or.kr 출주표 텍스트를 붙여넣으세요 (Cmd+V)...")
        self.text_edit.setStyleSheet(
            "QPlainTextEdit { background-color: rgba(255,255,255,0.07); color: #ffffff;"
            "border: 1px solid rgba(255,255,255,0.16); border-radius: 12px; padding: 10px; font-size: 12px; }"
        )
        layout.addWidget(self.text_edit, 1)

        btns = QHBoxLayout()
        btn_cancel = QPushButton("취소")
        btn_cancel.setObjectName("GhostBtn")
        btn_cancel.clicked.connect(self.reject)

        btn_parse = QPushButton("분석 후 적용")
        btn_parse.setObjectName("PrimaryBtn")
        btn_parse.clicked.connect(self._parse_and_accept)
        btns.addWidget(btn_cancel)
        btns.addStretch()
        btns.addWidget(btn_parse)
        layout.addLayout(btns)

    def _parse_and_accept(self):
        try:
            self.parsed_races = parse_kcycle_pasted_text(self.text_edit.toPlainText())
            self.accept()
        except Exception as e:
            QMessageBox.warning(self, "텍스트 분석 실패", str(e))


class LiveEditDialog(QDialog):
    """Edit active rider names, info, and team affiliations live without stopping tracking."""

    def __init__(self, players_dict: dict, parent=None):
        super().__init__(parent)
        self.setWindowTitle("라이브 선수 정보 즉석 수정")
        self.resize(620, 460)
        self.setStyleSheet(ATMOSPHERIC_QSS + "QDialog { background-color: #0b1326; }")
        self.result_players = None
        self._inputs = {}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(12)

        lbl = QLabel("라이브 선수 정보 즉석 편집")
        lbl.setStyleSheet("color: #ffffff; font-size: 18px; font-weight: 700;")
        layout.addWidget(lbl)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        s_layout = QVBoxLayout(content)
        s_layout.setSpacing(8)

        for p_id in PLAYER_CLASS_IDS:
            if p_id not in players_dict:
                continue
            info = players_dict[p_id]
            rank_num = p_id.split("_")[0]
            rgb = KEIRIN_COLORS.get(rank_num, (173, 201, 235))
            is_bright = (rgb[0] * 299 + rgb[1] * 587 + rgb[2] * 114) / 1000 > 145
            txt_col = "#0f172a" if is_bright else "#ffffff"

            row_w = QFrame()
            row_w.setStyleSheet(
                "QFrame { background-color: rgba(255,255,255,0.06);"
                "border: 1px solid rgba(255,255,255,0.12); border-radius: 12px; }"
            )
            r_lay = QHBoxLayout(row_w)
            r_lay.setContentsMargins(10, 8, 10, 8)
            r_lay.setSpacing(8)

            badge = QLabel(rank_num)
            badge.setFixedSize(30, 30)
            badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
            badge.setStyleSheet(
                f"background-color: rgb({rgb[0]},{rgb[1]},{rgb[2]}); color: {txt_col};"
                "border-radius: 15px; font-weight: 700;"
            )
            t1 = QLineEdit(info.get("text1", ""))
            t1.setMaxLength(6)
            t1.setPlaceholderText("이름")
            t2 = QLineEdit(info.get("text2", ""))
            t2.setPlaceholderText("보조 정보")
            tm = QLineEdit(info.get("team_name", "개인"))
            tm.setPlaceholderText("팀명")

            r_lay.addWidget(badge)
            r_lay.addWidget(t1, 2)
            r_lay.addWidget(t2, 3)
            r_lay.addWidget(tm, 2)
            s_layout.addWidget(row_w)
            self._inputs[p_id] = (t1, t2, tm)

        s_layout.addStretch()
        scroll.setWidget(content)
        layout.addWidget(scroll, 1)

        btns = QHBoxLayout()
        btn_cancel = QPushButton("취소")
        btn_cancel.setObjectName("GhostBtn")
        btn_cancel.clicked.connect(self.reject)
        btn_apply = QPushButton("라이브 즉시 반영")
        btn_apply.setObjectName("PrimaryBtn")
        btn_apply.clicked.connect(self._apply)
        btns.addWidget(btn_cancel)
        btns.addStretch()
        btns.addWidget(btn_apply)
        layout.addLayout(btns)

    def _apply(self):
        out = {}
        for p_id, (t1, t2, tm) in self._inputs.items():
            out[p_id] = {
                "text1": t1.text().strip(),
                "text2": t2.text().strip(),
                "team_name": tm.text().strip() or "개인",
            }
        self.result_players = out
        self.accept()


class ProgramOutputWindow(QWidget):
    """Clean Program Output window for OBS Window Capture / Live Fullscreen Broadcast."""

    def __init__(self, controller):
        super().__init__()
        self.controller = controller
        self.setWindowTitle("Keirin AI Tracker — Program Output")
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.video_widget = VideoWidget(is_preview=False)
        self.video_widget.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.video_widget.bind(controller.renderer, controller.ui_state)
        self.video_widget.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.video_widget.customContextMenuRequested.connect(
            lambda pos: self.controller.show_context_menu(self.video_widget.mapToGlobal(pos), from_preview=False)
        )
        layout.addWidget(self.video_widget)

        # Level 3 Elevated Glass Toast
        self.status_label = QLabel(self)
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status_label.setStyleSheet(
            "background-color: rgba(19, 27, 46, 220);"
            "color: #ffffff;"
            "border: 1px solid rgba(255, 255, 255, 0.24);"
            "border-radius: 20px;"
            "font-size: 15px;"
            "font-weight: 600;"
            "padding: 12px 24px;"
        )
        self.status_label.hide()
        self._toast_timer = QTimer(self)
        self._toast_timer.setSingleShot(True)
        self._toast_timer.timeout.connect(self.status_label.hide)
        self._drag_offset = None
        self.drag_locked = True

        if controller.config["source_type"] == "capture":
            self.setWindowFlags(Qt.WindowType.FramelessWindowHint)
            self.resize(1280, 720)
        else:
            self.resize(1280, 720)

    def move_to_screen(self, screen_idx: int, fullscreen: bool = True):
        screens = QGuiApplication.screens()
        if not screens or not (0 <= screen_idx < len(screens)):
            return
        geom = screens[screen_idx].geometry()
        self.showNormal()
        self.move(geom.topLeft())
        if fullscreen:
            self.showFullScreen()
        else:
            self.resize(min(1280, geom.width()), min(720, geom.height()))
            self.show()

    def set_alpha_window_mode(self, enabled: bool):
        """Toggle true RGBA translucent window flags WITHOUT forcing AlwaysOnTop over the Control Panel."""
        was_visible = self.isVisible()
        geom = self.geometry()
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, enabled)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, enabled)
        if enabled:
            self.setWindowFlags(Qt.WindowType.FramelessWindowHint)
        else:
            if self.controller.config["source_type"] == "capture":
                self.setWindowFlags(Qt.WindowType.FramelessWindowHint)
            else:
                self.setWindowFlags(Qt.WindowType.Window)
        self.setGeometry(geom)
        if was_visible:
            self.show()
            # Keep Control Panel on top so alpha output never blocks live controls
            self.controller.raise_()
            self.controller.activateWindow()
        self.video_widget.update()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and not self.drag_locked:
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._drag_offset is not None and not self.drag_locked and (event.buttons() & Qt.MouseButton.LeftButton):
            self.move(event.globalPosition().toPoint() - self._drag_offset)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        self._drag_offset = None
        super().mouseReleaseEvent(event)

    def show_toast(self, message: str, duration_ms: int = 1600):
        self.status_label.setText(message)
        self.status_label.adjustSize()
        self.status_label.move(int((self.width() - self.status_label.width()) / 2), 24)
        self.status_label.show()
        self.status_label.raise_()
        self._toast_timer.start(duration_ms)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "status_label") and self.status_label.isVisible():
            self.status_label.adjustSize()
            self.status_label.move(int((self.width() - self.status_label.width()) / 2), 24)

    def keyPressEvent(self, event):
        if self.controller.handle_key_event(event):
            event.accept()
            return
        super().keyPressEvent(event)

    def closeEvent(self, event):
        # Closing output window only hides it while Control Panel is running
        if not getattr(self.controller, "_closing", False) and self.controller.isVisible():
            self.hide()
            self.controller.sync_controls()
            event.ignore()
        else:
            event.accept()


class ControlPanelWindow(QWidget):
    """
    Broadcast Studio Live Control Console:
    - Top 40px Telemetry & System Bar (PGM Tally, Live Source Switch, Manual REC, 3Hz Diagnostics)
    - Left 16:9 Live Preview Monitor (Preview-only Safe Guides, Debug BBox, Confusion Ring)
    - Right 2-Tab Control Dock ([ON-AIR] / [TUNE · LINEUP]) with 7-Rider Live Matrix
    """

    VARIANT_ORDER = [("A", "TV 방송형"), ("B", "팀 연대형"), ("G", "트랙 링")]

    def __init__(self, config):
        super().__init__()
        self.config = dict(config)
        self._closing = False
        self._saved_settings = load_app_settings()

        # Merge persisted user preferences (while respecting explicit wizard selections)
        if "api_key" not in self.config and self._saved_settings.get("api_key"):
            self.config["api_key"] = self._saved_settings["api_key"]
        self.config.setdefault("conf_thresh", float(self._saved_settings.get("conf_thresh", 0.22)))
        self.config.setdefault("smoothing_scale", float(self._saved_settings.get("smoothing_scale", 1.0)))

        self.setWindowTitle("Keirin AI Tracker — Broadcast Studio Control")
        self.resize(1280, 760)
        self.setMinimumSize(1000, 640)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setStyleSheet(ATMOSPHERIC_QSS)

        variant = self.config.get("design_variant") or self._saved_settings.get("design_variant", "A")
        self.ui_state = {
            "design_variant": variant,
            "show_team_lines": True,
            "show_overlays": True,
            "show_telemetry": True,
            "skyline_rail": bool(self._saved_settings.get("skyline_rail", False)),
            "stabilize_strong": bool(self._saved_settings.get("stabilize_strong", True)),
            "focused_num": None,
            "muted_nums": set(),
            "bg_mode": self._saved_settings.get("bg_mode", "video"),
            "show_debug_bbox": False,
            "show_safe_guides": bool(self._saved_settings.get("show_safe_guides", False)),
        }

        self.renderer = Renderer(self.config)
        self.alpha_sender = AlphaStreamSender("KeirinTracker Alpha")

        initial_races = self.config.get("races") or [
            {"race_no": self.config.get("race_no", 1), "title": self.config.get("race_title", "1경주"), "players": self.config.get("players", {})}
        ]
        self.lineup_manager = RaceLineupManager(initial_races)
        start_idx = int(self.config.get("race_start_index", 0))
        if 0 <= start_idx < len(self.lineup_manager.races):
            self.lineup_manager.current_index = start_idx
        self._api_worker = None

        # Video metadata & manual recording state (no forced auto-overwrite recording!)
        self._video_fps = 30.0
        self._video_w = 1920
        self._video_h = 1080
        self.export_worker = None
        self._rec_start_ts = None

        # Swap & confusion alert state
        self._swap_mode = False
        self._swap_first_num = None
        self._dismissed_confusion = None
        self._active_confusion_pair = None
        self._last_packet = None

        # Root vertical layout: Top Telemetry Bar + Main Split Workspace
        outer = QVBoxLayout(self)
        outer.setContentsMargins(14, 12, 14, 14)
        outer.setSpacing(10)

        # ==================================================================
        # TOP TELEMETRY & SYSTEM BAR (Fixed compact header)
        # ==================================================================
        topbar = QFrame()
        topbar.setObjectName("DockPanel")
        topbar.setFixedHeight(44)
        tb_row = QHBoxLayout(topbar)
        tb_row.setContentsMargins(10, 4, 10, 4)
        tb_row.setSpacing(8)

        self.btn_tally = QPushButton("● PGM LIVE")
        self.btn_tally.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_tally.setFixedHeight(30)
        self.btn_tally.clicked.connect(self.toggle_output_window)
        tb_row.addWidget(self.btn_tally)

        self.btn_switch_file = QPushButton("영상 열기")
        self.btn_switch_file.setObjectName("ToggleBtn")
        self.btn_switch_file.setFixedHeight(30)
        self.btn_switch_file.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_switch_file.clicked.connect(self.switch_video_file)
        tb_row.addWidget(self.btn_switch_file)

        self.btn_switch_cap = QPushButton("캡처카드")
        self.btn_switch_cap.setObjectName("ToggleBtn")
        self.btn_switch_cap.setFixedHeight(30)
        self.btn_switch_cap.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_switch_cap.clicked.connect(self.switch_capture_device)
        tb_row.addWidget(self.btn_switch_cap)

        self.btn_rec = QPushButton("● REC 대기")
        self.btn_rec.setObjectName("ToggleBtn")
        self.btn_rec.setCheckable(True)
        self.btn_rec.setFixedHeight(30)
        self.btn_rec.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_rec.clicked.connect(self.toggle_recording)
        tb_row.addWidget(self.btn_rec)

        tb_row.addStretch()

        self.lbl_diag_fps = QLabel("FPS --")
        self.lbl_diag_fps.setStyleSheet("color: #86efac; font-size: 12px; font-weight: 700; padding: 0 4px;")
        self.lbl_diag_ms = QLabel("추론 --ms")
        self.lbl_diag_ms.setStyleSheet("color: #dae2fd; font-size: 12px; font-weight: 600; padding: 0 4px;")
        self.lbl_device = QLabel("로딩 중...")
        self.lbl_device.setStyleSheet(
            "color: #ffffff; background-color: rgba(250, 144, 0, 0.25);"
            "border: 1px solid rgba(250, 144, 0, 0.65); border-radius: 6px;"
            "font-size: 11px; font-weight: 700; padding: 2px 8px;"
        )
        self.lbl_diag_ndi = QLabel("NDI OFF")
        self.lbl_diag_ndi.setStyleSheet("color: #94a3b8; font-size: 11px; font-weight: 600; padding: 0 4px;")
        self.lbl_diag_drop = QLabel("Drop 0")
        self.lbl_diag_drop.setStyleSheet("color: #94a3b8; font-size: 11px; font-weight: 600; padding: 0 4px;")

        for w_diag in (self.lbl_diag_fps, self.lbl_diag_ms, self.lbl_device, self.lbl_diag_ndi, self.lbl_diag_drop):
            tb_row.addWidget(w_diag)

        outer.addWidget(topbar)

        # ==================================================================
        # MAIN WORKSPACE SPLIT: Left Live Preview + Right 2-Tab Control Dock
        # ==================================================================
        root = QHBoxLayout()
        root.setSpacing(14)

        # --- Left: Live Preview Monitor ---
        left_col = QVBoxLayout()
        left_col.setSpacing(8)

        preview_frame = QFrame()
        preview_frame.setObjectName("DockPanel")
        pf_layout = QVBoxLayout(preview_frame)
        pf_layout.setContentsMargins(6, 6, 6, 6)

        self.preview_widget = VideoWidget(is_preview=True)
        self.preview_widget.bind(self.renderer, self.ui_state)
        self.preview_widget.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.preview_widget.customContextMenuRequested.connect(
            lambda pos: self.show_context_menu(self.preview_widget.mapToGlobal(pos), from_preview=True)
        )
        pf_layout.addWidget(self.preview_widget)
        left_col.addWidget(preview_frame, 1)

        # Operator-only inline status bar (NEVER sent to ProgramOutputWindow)
        status_row = QHBoxLayout()
        self.lbl_status = QLabel("모델 초기화 중...")
        self.lbl_status.setStyleSheet("color: #7dd3fc; font-size: 12px; font-weight: 600; padding: 0 4px;")
        status_row.addWidget(self.lbl_status, 1)
        lbl_hint = QLabel("우클릭 메뉴 · 단축키 1-7/0, M, T, A, K, S, G, H, B, Shift+R")
        lbl_hint.setStyleSheet("color: #64748b; font-size: 11px;")
        status_row.addWidget(lbl_hint)
        left_col.addLayout(status_row)

        # Playback Transport Bar (shown for file mode)
        self.transport_bar = QFrame()
        self.transport_bar.setObjectName("DockPanel")
        tb_layout = QHBoxLayout(self.transport_bar)
        tb_layout.setContentsMargins(12, 8, 12, 8)
        tb_layout.setSpacing(8)

        self.btn_play_pause = QPushButton("일시정지 (Space)")
        self.btn_play_pause.setObjectName("ToggleBtn")
        self.btn_play_pause.setCheckable(True)
        self.btn_play_pause.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_play_pause.clicked.connect(self.toggle_pause)
        tb_layout.addWidget(self.btn_play_pause)

        self.speed_buttons = {}
        self.speed_group = QButtonGroup(self)
        self.speed_group.setExclusive(True)
        for spd in (0.25, 0.5, 1.0):
            sb = QPushButton(f"{spd:g}x")
            sb.setObjectName("ToggleBtn")
            sb.setCheckable(True)
            sb.setFixedWidth(48)
            sb.setCursor(Qt.CursorShape.PointingHandCursor)
            if spd == 1.0:
                sb.setChecked(True)
            sb.clicked.connect(lambda checked, s=spd: self.set_playback_speed(s))
            self.speed_group.addButton(sb)
            self.speed_buttons[spd] = sb
            tb_layout.addWidget(sb)

        self.seek_slider = QSlider(Qt.Orientation.Horizontal)
        self.seek_slider.setRange(0, 100)
        self._seeking = False
        self.seek_slider.sliderPressed.connect(lambda: setattr(self, "_seeking", True))
        self.seek_slider.sliderReleased.connect(self._on_seek_released)
        tb_layout.addWidget(self.seek_slider, 1)

        self.lbl_frame_counter = QLabel("0 / 0")
        self.lbl_frame_counter.setStyleSheet("color: #c4c7c8; font-size: 12px; min-width: 72px;")
        self.lbl_frame_counter.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        tb_layout.addWidget(self.lbl_frame_counter)

        if self.config.get("source_type") != "file":
            self.transport_bar.hide()
        left_col.addWidget(self.transport_bar)

        root.addLayout(left_col, 1)

        # --- Right: 2-Tab Control Dock ([ON-AIR] / [TUNE · LINEUP]) ---
        dock = QFrame()
        dock.setObjectName("DockPanel")
        dock.setFixedWidth(356)
        dock_outer = QVBoxLayout(dock)
        dock_outer.setContentsMargins(6, 6, 6, 6)
        dock_outer.setSpacing(6)

        # Tab Switcher Header
        tab_bar = QFrame()
        tab_bar.setObjectName("SegmentedBar")
        tab_lay = QHBoxLayout(tab_bar)
        tab_lay.setContentsMargins(4, 4, 4, 4)
        tab_lay.setSpacing(4)

        self.btn_tab_onair = QPushButton("ON-AIR 제어")
        self.btn_tab_onair.setCheckable(True)
        self.btn_tab_onair.setChecked(True)
        self.btn_tab_onair.setProperty("segment", True)
        self.btn_tab_onair.setCursor(Qt.CursorShape.PointingHandCursor)

        self.btn_tab_tune = QPushButton("TUNE · 출주표")
        self.btn_tab_tune.setCheckable(True)
        self.btn_tab_tune.setProperty("segment", True)
        self.btn_tab_tune.setCursor(Qt.CursorShape.PointingHandCursor)

        self.tab_btn_group = QButtonGroup(self)
        self.tab_btn_group.setExclusive(True)
        self.tab_btn_group.addButton(self.btn_tab_onair)
        self.tab_btn_group.addButton(self.btn_tab_tune)
        tab_lay.addWidget(self.btn_tab_onair)
        tab_lay.addWidget(self.btn_tab_tune)
        dock_outer.addWidget(tab_bar)

        self.dock_stack = QStackedWidget()
        self.btn_tab_onair.clicked.connect(lambda: self.dock_stack.setCurrentIndex(0))
        self.btn_tab_tune.clicked.connect(lambda: self.dock_stack.setCurrentIndex(1))

        self.dock_stack.addWidget(self._build_onair_tab())
        self.dock_stack.addWidget(self._build_tune_tab())
        dock_outer.addWidget(self.dock_stack, 1)

        root.addWidget(dock)
        outer.addLayout(root, 1)

        # Spawn Program Output Window with drag lock restored from settings
        self.output_window = ProgramOutputWindow(self)
        self.output_window.drag_locked = bool(self._saved_settings.get("drag_locked", True))
        self.output_window.move(80, 80)
        if self.ui_state["bg_mode"] == "alpha":
            self.output_window.set_alpha_window_mode(True)
        self.output_window.show()

        # Prevent buttons from stealing Space/keyboard focus
        for btn in self.findChildren(QPushButton):
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        # Start Tracking Thread (async model load!)
        self.thread = None
        self._start_tracking_thread(self.config)

        # 3Hz Engineering Diagnostics & 7-Rider LED Polling Timer (zero 60Hz QSS thrash)
        self._diag_timer = QTimer(self)
        self._diag_timer.setInterval(333)
        self._diag_timer.timeout.connect(self._poll_diagnostics)
        self._diag_timer.start()

        self.sync_controls()
        QTimer.singleShot(50, self.raise_)

    # ------------------------------------------------------------------
    # Dock Tab Builders
    # ------------------------------------------------------------------
    def _build_onair_tab(self) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        content = QWidget()
        lay = QVBoxLayout(content)
        lay.setContentsMargins(6, 4, 6, 8)
        lay.setSpacing(9)

        # Contextual 1-Click Confusion Recovery Bar (auto-shown when 3<->7 or 1<->5 collide)
        self.confusion_bar = QFrame()
        self.confusion_bar.setStyleSheet(
            "QFrame { background-color: rgba(250, 144, 0, 0.18);"
            "border: 1px solid rgba(250, 144, 0, 0.72); border-radius: 10px; }"
        )
        cb_lay = QHBoxLayout(self.confusion_bar)
        cb_lay.setContentsMargins(8, 6, 8, 6)
        cb_lay.setSpacing(6)
        self.lbl_confusion = QLabel("⚠ 혼동 의심: 3↔7")
        self.lbl_confusion.setStyleSheet("color: #fde68a; font-size: 12px; font-weight: 700; border: none; background: transparent;")
        btn_quick_swap = QPushButton("즉시 스왑")
        btn_quick_swap.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_quick_swap.setStyleSheet(
            "background-color: #fa9000; color: #000000; border: none; border-radius: 6px;"
            "font-size: 11px; font-weight: 800; padding: 4px 8px;"
        )
        btn_quick_swap.clicked.connect(self._apply_quick_confusion_swap)
        btn_dismiss_conf = QPushButton("무시")
        btn_dismiss_conf.setObjectName("ToggleBtn")
        btn_dismiss_conf.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_dismiss_conf.setStyleSheet("padding: 4px 6px; font-size: 11px;")
        btn_dismiss_conf.clicked.connect(self._dismiss_confusion_alert)
        cb_lay.addWidget(self.lbl_confusion, 1)
        cb_lay.addWidget(btn_quick_swap)
        cb_lay.addWidget(btn_dismiss_conf)
        self.confusion_bar.hide()
        lay.addWidget(self.confusion_bar)

        # Active Manual Swap Banner
        self.swap_banner = QFrame()
        self.swap_banner.setStyleSheet(
            "QFrame { background-color: rgba(56, 189, 248, 0.14);"
            "border: 1px solid rgba(56, 189, 248, 0.55); border-radius: 8px; }"
        )
        sb_lay = QHBoxLayout(self.swap_banner)
        sb_lay.setContentsMargins(8, 5, 8, 5)
        self.lbl_swap_status = QLabel("")
        self.lbl_swap_status.setStyleSheet("color: #bae6fd; font-size: 11px; font-weight: 700; border: none; background: transparent;")
        btn_clear_swaps = QPushButton("스왑 해제")
        btn_clear_swaps.setObjectName("ToggleBtn")
        btn_clear_swaps.setStyleSheet("padding: 3px 7px; font-size: 11px;")
        btn_clear_swaps.clicked.connect(self.clear_manual_swaps)
        sb_lay.addWidget(self.lbl_swap_status, 1)
        sb_lay.addWidget(btn_clear_swaps)
        self.swap_banner.hide()
        lay.addWidget(self.swap_banner)

        # 1. Overlay Preset
        lay.addWidget(self._make_dock_header("OVERLAY PRESET (M)"))
        seg_bar = QFrame()
        seg_bar.setObjectName("SegmentedBar")
        seg_layout = QHBoxLayout(seg_bar)
        seg_layout.setContentsMargins(4, 4, 4, 4)
        seg_layout.setSpacing(4)
        self.preset_buttons = {}
        self.preset_group = QButtonGroup(self)
        self.preset_group.setExclusive(True)
        for code, title in self.VARIANT_ORDER:
            btn = QPushButton(title)
            btn.setCheckable(True)
            btn.setProperty("segment", True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda checked, c=code: self.set_design_variant(c))
            self.preset_group.addButton(btn)
            self.preset_buttons[code] = btn
            seg_layout.addWidget(btn)
        lay.addWidget(seg_bar)

        # 2. 7-Rider Live Matrix Strip (Spotlight + LED + Mute + Manual Swap)
        strip_head = QHBoxLayout()
        strip_head.addWidget(self._make_dock_header("7-RIDER LIVE STRIP (1–7 / 0)"))
        strip_head.addStretch()
        self.btn_swap_mode = QPushButton("ID 스왑")
        self.btn_swap_mode.setObjectName("ToggleBtn")
        self.btn_swap_mode.setCheckable(True)
        self.btn_swap_mode.setStyleSheet("padding: 3px 8px; font-size: 11px;")
        self.btn_swap_mode.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_swap_mode.clicked.connect(self.toggle_swap_mode)
        btn_clear_focus = QPushButton("포커스 해제")
        btn_clear_focus.setObjectName("ToggleBtn")
        btn_clear_focus.setStyleSheet("padding: 3px 8px; font-size: 11px;")
        btn_clear_focus.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_clear_focus.clicked.connect(lambda: self.toggle_focus(None))
        strip_head.addWidget(self.btn_swap_mode)
        strip_head.addWidget(btn_clear_focus)
        lay.addLayout(strip_head)

        self.focus_buttons = {}
        self.rider_name_labels = {}
        self.rider_led_labels = {}
        self.rider_mute_buttons = {}

        for idx in range(1, 8):
            num = str(idx)
            cid = PLAYER_CLASS_IDS[idx - 1]
            rgb = KEIRIN_COLORS[num]
            border_c = "rgba(255,255,255,0.85)" if num == "2" else f"rgb({rgb[0]},{rgb[1]},{rgb[2]})"
            tint_c = "rgba(255,255,255,0.20)" if num == "2" else f"rgba({rgb[0]},{rgb[1]},{rgb[2]},0.28)"

            row_w = QWidget()
            r_lay = QHBoxLayout(row_w)
            r_lay.setContentsMargins(0, 0, 0, 0)
            r_lay.setSpacing(6)

            p_name = (self.config.get("players", {}).get(cid, {}).get("text1") or f"{num}번").strip()
            btn = QPushButton(f" {num}   {p_name}")
            btn.setCheckable(True)
            btn.setFixedHeight(34)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setStyleSheet(f"""
                QPushButton {{
                    text-align: left;
                    padding: 0 10px;
                    background-color: rgba(255, 255, 255, 0.05);
                    border: 1px solid rgba(255, 255, 255, 0.14);
                    border-left: 5px solid {border_c};
                    border-radius: 8px;
                    color: #ffffff;
                    font-size: 13px;
                    font-weight: 700;
                }}
                QPushButton:hover {{ background-color: rgba(255, 255, 255, 0.12); }}
                QPushButton:checked {{
                    background-color: {tint_c};
                    border: 2px solid {border_c};
                    border-left: 5px solid {border_c};
                }}
            """)
            btn.clicked.connect(lambda checked, n=num: self._on_rider_row_clicked(n))
            self.focus_buttons[num] = btn

            led = QLabel("●")
            led.setFixedWidth(16)
            led.setAlignment(Qt.AlignmentFlag.AlignCenter)
            led.setStyleSheet("color: #64748b; font-size: 12px;")
            led.setToolTip("추적 상태 (녹:잠금 / 주황:보간 / 회:미감지)")
            self.rider_led_labels[num] = led

            mute_btn = QPushButton("표시")
            mute_btn.setCheckable(True)
            mute_btn.setFixedSize(46, 32)
            mute_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            mute_btn.setStyleSheet("""
                QPushButton {
                    background-color: rgba(255, 255, 255, 0.06);
                    border: 1px solid rgba(255, 255, 255, 0.14);
                    border-radius: 7px;
                    color: #cbd5e1;
                    font-size: 11px;
                    font-weight: 700;
                }
                QPushButton:checked {
                    background-color: rgba(239, 68, 68, 0.25);
                    border-color: rgba(239, 68, 68, 0.7);
                    color: #fecaca;
                }
            """)
            mute_btn.clicked.connect(lambda checked, n=num: self.toggle_rider_mute(n))
            self.rider_mute_buttons[num] = mute_btn

            r_lay.addWidget(btn, 1)
            r_lay.addWidget(led)
            r_lay.addWidget(mute_btn)
            lay.addWidget(row_w)

        # 3. Live Layer Toggles
        lay.addWidget(self._make_dock_header("LAYERS & BROADCAST"))
        toggle_grid = QGridLayout()
        toggle_grid.setSpacing(7)

        self.btn_team_lines = self._make_toggle_btn("연대 연결선 (T)", self.toggle_team_lines)
        self.btn_telemetry = self._make_toggle_btn("스퍼트 표시 (A)", self.toggle_telemetry)
        self.btn_bg_mode = self._make_toggle_btn("배경: 영상 (G)", self.cycle_bg_mode, checkable=False)
        self.btn_overlay = self._make_toggle_btn("오버레이 ON (H)", self.toggle_overlays)
        self.btn_skyline = self._make_toggle_btn("스카이라인 레일 (K)", self.toggle_skyline_rail)
        self.btn_stabilize = self._make_toggle_btn("흔들림 억제: 강함 (S)", self.toggle_stabilize)

        toggle_grid.addWidget(self.btn_team_lines, 0, 0)
        toggle_grid.addWidget(self.btn_telemetry, 0, 1)
        toggle_grid.addWidget(self.btn_bg_mode, 1, 0)
        toggle_grid.addWidget(self.btn_overlay, 1, 1)
        toggle_grid.addWidget(self.btn_skyline, 2, 0)
        toggle_grid.addWidget(self.btn_stabilize, 2, 1)
        lay.addLayout(toggle_grid)

        # Guarded Cut / Tracker Reset + Program Output Controls
        btn_reset = QPushButton("트래커 즉시 리셋 · 컷 대응 (Shift+R)")
        btn_reset.setObjectName("GhostBtn")
        btn_reset.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_reset.clicked.connect(self.reset_tracker_now)
        lay.addWidget(btn_reset)

        lay.addWidget(self._make_dock_header("PROGRAM OUTPUT"))
        out_row = QHBoxLayout()
        out_row.setSpacing(7)
        self.btn_output_win = QPushButton("송출 창 숨기기")
        self.btn_output_win.setObjectName("GhostBtn")
        self.btn_output_win.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_output_win.clicked.connect(self.toggle_output_window)

        btn_fs = QPushButton("송출 전체화면")
        btn_fs.setObjectName("GhostBtn")
        btn_fs.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_fs.clicked.connect(self.toggle_output_fullscreen)
        out_row.addWidget(self.btn_output_win)
        out_row.addWidget(btn_fs)
        lay.addLayout(out_row)

        btn_stop = QPushButton("추적 종료 (Ctrl+X)")
        btn_stop.setObjectName("DangerBtn")
        btn_stop.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_stop.clicked.connect(self.close)
        lay.addWidget(btn_stop)

        lay.addStretch()
        scroll.setWidget(content)
        return scroll

    def _build_tune_tab(self) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        content = QWidget()
        lay = QVBoxLayout(content)
        lay.setContentsMargins(6, 4, 6, 8)
        lay.setSpacing(10)

        # 1. Live Inference & Smoothing Tuning
        lay.addWidget(self._make_dock_header("AI 트래킹 미세 조정"))

        conf_box = QFrame()
        conf_box.setStyleSheet("QFrame { background: rgba(255,255,255,0.05); border: 1px solid rgba(255,255,255,0.12); border-radius: 10px; }")
        c_lay = QVBoxLayout(conf_box)
        c_lay.setContentsMargins(10, 8, 10, 8)
        c_head = QHBoxLayout()
        c_lbl = QLabel("신뢰도 임계값 (낮을수록 잘 잡힘 · 오탐↑)")
        c_lbl.setStyleSheet("font-size: 12px; font-weight: 600; border: none; background: transparent;")
        self.lbl_conf_val = QLabel(f"{self.config['conf_thresh']:.2f}")
        self.lbl_conf_val.setStyleSheet("color: #7dd3fc; font-size: 12px; font-weight: 700; border: none; background: transparent;")
        c_head.addWidget(c_lbl)
        c_head.addStretch()
        c_head.addWidget(self.lbl_conf_val)
        c_lay.addLayout(c_head)
        self.slider_conf = QSlider(Qt.Orientation.Horizontal)
        self.slider_conf.setRange(10, 60)
        self.slider_conf.setValue(int(round(self.config["conf_thresh"] * 100)))
        self.slider_conf.valueChanged.connect(self._on_conf_slider_changed)
        c_lay.addWidget(self.slider_conf)
        c_hint = QLabel("낮춤(0.15~0.20): 원거리·가림 포착↑  |  높임(0.30+): 관중·배경 오탐↓")
        c_hint.setWordWrap(True)
        c_hint.setStyleSheet("color: #94a3b8; font-size: 10.5px; border: none; background: transparent;")
        c_lay.addWidget(c_hint)
        lay.addWidget(conf_box)

        sm_box = QFrame()
        sm_box.setStyleSheet("QFrame { background: rgba(255,255,255,0.05); border: 1px solid rgba(255,255,255,0.12); border-radius: 10px; }")
        s_lay = QVBoxLayout(sm_box)
        s_lay.setContentsMargins(10, 8, 10, 8)
        s_head = QHBoxLayout()
        s_lbl = QLabel("필터 반응 속도 (낮을수록 부드러움)")
        s_lbl.setStyleSheet("font-size: 12px; font-weight: 600; border: none; background: transparent;")
        self.lbl_smooth_val = QLabel(f"{self.config['smoothing_scale']:.2f}x")
        self.lbl_smooth_val.setStyleSheet("color: #7dd3fc; font-size: 12px; font-weight: 700; border: none; background: transparent;")
        s_head.addWidget(s_lbl)
        s_head.addStretch()
        s_head.addWidget(self.lbl_smooth_val)
        s_lay.addLayout(s_head)
        self.slider_smooth = QSlider(Qt.Orientation.Horizontal)
        self.slider_smooth.setRange(40, 180)
        self.slider_smooth.setValue(int(round(self.config["smoothing_scale"] * 100)))
        self.slider_smooth.valueChanged.connect(self._on_smooth_slider_changed)
        s_lay.addWidget(self.slider_smooth)
        s_hint = QLabel("낮춤(0.4~0.8x): 출렁임 최소화  |  높임(1.2x+): 고속 추월 즉각 추종")
        s_hint.setWordWrap(True)
        s_hint.setStyleSheet("color: #94a3b8; font-size: 10.5px; border: none; background: transparent;")
        s_lay.addWidget(s_hint)
        lay.addWidget(sm_box)

        # Preview-Only Diagnostic Overlays (NEVER on Program Output)
        lay.addWidget(self._make_dock_header("PREVIEW 전용 진단 (본방 미노출)"))
        diag_grid = QGridLayout()
        diag_grid.setSpacing(7)
        self.btn_debug_bbox = self._make_toggle_btn("디버그 BBox (B)", self.toggle_debug_bbox)
        self.btn_safe_guides = self._make_toggle_btn("안전 영역 90%", self.toggle_safe_guides)
        diag_grid.addWidget(self.btn_debug_bbox, 0, 0)
        diag_grid.addWidget(self.btn_safe_guides, 0, 1)
        lay.addLayout(diag_grid)

        # Multi-Monitor Output Router & Drag Lock
        lay.addWidget(self._make_dock_header("멀티모니터 송출 라우터"))
        self.combo_monitor = QComboBox()
        self._refresh_monitors()
        lay.addWidget(self.combo_monitor)

        mon_row = QHBoxLayout()
        mon_row.setSpacing(7)
        btn_route_fs = QPushButton("선택 모니터 풀스크린")
        btn_route_fs.setObjectName("ToggleBtn")
        btn_route_fs.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_route_fs.clicked.connect(self.route_output_to_selected_monitor)

        self.btn_drag_lock = self._make_toggle_btn("드래그 잠금", self.toggle_drag_lock)
        mon_row.addWidget(btn_route_fs, 1)
        mon_row.addWidget(self.btn_drag_lock)
        lay.addLayout(mon_row)

        # Race Lineup Switcher + API Import (re-linked!)
        lay.addWidget(self._make_dock_header("RACE LINEUP (Ctrl+R)"))
        race_nav = QHBoxLayout()
        race_nav.setSpacing(6)
        btn_prev_race = QPushButton("◀")
        btn_prev_race.setObjectName("ToggleBtn")
        btn_prev_race.setFixedWidth(38)
        btn_prev_race.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_prev_race.clicked.connect(self.load_prev_race_data)

        self.lbl_race_title = QLabel("1경주 (1/1)")
        self.lbl_race_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_race_title.setStyleSheet("color: #ffffff; font-size: 12px; font-weight: 600;")

        btn_next_race = QPushButton("▶")
        btn_next_race.setObjectName("ToggleBtn")
        btn_next_race.setFixedWidth(38)
        btn_next_race.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_next_race.clicked.connect(self.load_next_race_data)

        race_nav.addWidget(btn_prev_race)
        race_nav.addWidget(self.lbl_race_title, 1)
        race_nav.addWidget(btn_next_race)
        lay.addLayout(race_nav)

        self.lbl_alliance_info = QLabel(_format_alliance_summary(self.config.get("players", {})))
        self.lbl_alliance_info.setWordWrap(True)
        self.lbl_alliance_info.setStyleSheet("color: #adc9eb; font-size: 11px; padding: 2px 4px;")
        lay.addWidget(self.lbl_alliance_info)

        lineup_grid = QGridLayout()
        lineup_grid.setSpacing(6)
        btn_live_edit = QPushButton("선수 편집")
        btn_live_edit.setObjectName("ToggleBtn")
        btn_live_edit.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_live_edit.clicked.connect(self.open_live_edit)

        btn_kcycle_load = QPushButton("출주표(웹)")
        btn_kcycle_load.setObjectName("ToggleBtn")
        btn_kcycle_load.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_kcycle_load.clicked.connect(self.open_kcycle_import)

        btn_api_load = QPushButton("공공 API")
        btn_api_load.setObjectName("ToggleBtn")
        btn_api_load.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_api_load.clicked.connect(self.open_api_import)

        btn_load_json = QPushButton("JSON")
        btn_load_json.setObjectName("ToggleBtn")
        btn_load_json.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_load_json.clicked.connect(self.load_json_schedule)

        lineup_grid.addWidget(btn_live_edit, 0, 0)
        lineup_grid.addWidget(btn_kcycle_load, 0, 1)
        lineup_grid.addWidget(btn_api_load, 1, 0)
        lineup_grid.addWidget(btn_load_json, 1, 1)
        lay.addLayout(lineup_grid)

        lay.addStretch()
        scroll.setWidget(content)
        return scroll

    def _refresh_monitors(self):
        self.combo_monitor.clear()
        screens = QGuiApplication.screens()
        for idx, scr in enumerate(screens):
            g = scr.geometry()
            self.combo_monitor.addItem(f"Monitor {idx + 1} · {scr.name()} ({g.width()}×{g.height()})", idx)
        if len(screens) > 1:
            self.combo_monitor.setCurrentIndex(1)

    def _start_tracking_thread(self, cfg: dict):
        if self.thread is not None:
            try:
                self.thread.frame_ready.disconnect()
                self.thread.video_meta_ready.disconnect()
                self.thread.progress_updated.disconnect()
                self.thread.status_changed.disconnect()
                self.thread.device_ready.disconnect()
            except Exception:
                pass
            self.thread.stop()
            self.thread = None

        self.renderer.reset_smoothing()
        self.thread = TrackingThread(cfg)
        self.thread.video_meta_ready.connect(self.on_video_meta_ready)
        self.thread.progress_updated.connect(self.on_progress_updated)
        self.thread.frame_ready.connect(self.on_frame_ready)
        self.thread.status_changed.connect(self._on_thread_status)
        self.thread.device_ready.connect(lambda d: self.lbl_device.setText(d))
        self.thread.start()

        if cfg.get("source_type") == "file":
            self.transport_bar.show()
        else:
            self.transport_bar.hide()

    def _on_thread_status(self, msg: str):
        self.lbl_status.setText(msg)

    def paintEvent(self, event):
        painter = QPainter(self)
        base = QLinearGradient(0, 0, self.width(), self.height())
        base.setColorAt(0.0, QColor("#0b1326"))
        base.setColorAt(1.0, QColor("#060e20"))
        painter.fillRect(self.rect(), base)

    def _make_dock_header(self, text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setObjectName("DockHeader")
        return lbl

    def _make_toggle_btn(self, text: str, slot, checkable=True) -> QPushButton:
        btn = QPushButton(text)
        btn.setObjectName("ToggleBtn")
        btn.setCheckable(checkable)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.clicked.connect(slot)
        return btn

    def _persist_settings(self):
        save_app_settings({
            "design_variant": self.ui_state["design_variant"],
            "stabilize_strong": self.ui_state["stabilize_strong"],
            "skyline_rail": self.ui_state["skyline_rail"],
            "bg_mode": self.ui_state["bg_mode"],
            "show_safe_guides": self.ui_state["show_safe_guides"],
            "conf_thresh": round(self.slider_conf.value() / 100.0, 2),
            "smoothing_scale": round(self.slider_smooth.value() / 100.0, 2),
            "drag_locked": bool(self.output_window.drag_locked),
            "api_key": self.config.get("api_key", ""),
        })

    # ------------------------------------------------------------------
    # Right-Click Broadcast Context Menu
    # ------------------------------------------------------------------
    def show_context_menu(self, global_pos, from_preview=True):
        menu = QMenu(self)

        act_prev = QAction("미리보기 활성화 (Enable Preview)", self)
        act_prev.setCheckable(True)
        act_prev.setChecked(self.preview_widget.preview_enabled)
        act_prev.triggered.connect(self.toggle_preview)
        menu.addAction(act_prev)

        act_out = QAction(
            "송출 창 숨기기" if self.output_window.isVisible() else "송출 창 열기 (Program Output)",
            self,
        )
        act_out.triggered.connect(self.toggle_output_window)
        menu.addAction(act_out)

        act_fs = QAction("송출 창 전체화면 전환 (Alt+Enter)", self)
        act_fs.triggered.connect(self.toggle_output_fullscreen)
        menu.addAction(act_fs)

        menu.addSeparator()

        design_menu = menu.addMenu("오버레이 디자인")
        for code, label in self.VARIANT_ORDER:
            act = QAction(label, self)
            act.setCheckable(True)
            act.setChecked(self.ui_state["design_variant"] == code)
            act.triggered.connect(lambda checked, c=code: self.set_design_variant(c))
            design_menu.addAction(act)

        for lbl, key, fn in [
            ("연대 연결선 표시 (T)", "show_team_lines", self.toggle_team_lines),
            ("스퍼트 표시 (A)", "show_telemetry", self.toggle_telemetry),
            ("스카이라인 레일 (K)", "skyline_rail", self.toggle_skyline_rail),
            ("흔들림 강하게 억제 (S)", "stabilize_strong", self.toggle_stabilize),
            ("디버그 BBox · Preview 전용 (B)", "show_debug_bbox", self.toggle_debug_bbox),
            ("안전 영역 90% · Preview 전용", "show_safe_guides", self.toggle_safe_guides),
        ]:
            act = QAction(lbl, self)
            act.setCheckable(True)
            act.setChecked(bool(self.ui_state[key]))
            act.triggered.connect(fn)
            menu.addAction(act)

        bg_menu = menu.addMenu("송출 배경 모드 (G)")
        for mode_code, mode_lbl in [
            ("video", "라이브 영상 (기본)"),
            ("chroma", "크로마키 초록 (#00B140)"),
            ("alpha", "투명 알파 RGBA (NDI / 투명 창)"),
        ]:
            act = QAction(mode_lbl, self)
            act.setCheckable(True)
            act.setChecked(self.ui_state["bg_mode"] == mode_code)
            act.triggered.connect(lambda checked, m=mode_code: self.set_bg_mode(m))
            bg_menu.addAction(act)

        act_clean = QAction("오버레이 표시 (H)", self)
        act_clean.setCheckable(True)
        act_clean.setChecked(self.ui_state["show_overlays"])
        act_clean.triggered.connect(self.toggle_overlays)
        menu.addAction(act_clean)

        menu.addSeparator()
        act_reset = QAction("트래커 즉시 리셋 (Shift+R)", self)
        act_reset.triggered.connect(self.reset_tracker_now)
        menu.addAction(act_reset)

        menu.exec(global_pos)

    # ------------------------------------------------------------------
    # Windows & macOS Korean IME-safe Keyboard Shortcuts
    # ------------------------------------------------------------------
    def keyPressEvent(self, event):
        if self.handle_key_event(event):
            event.accept()
            return
        super().keyPressEvent(event)

    def handle_key_event(self, event) -> bool:
        if isinstance(QApplication.focusWidget(), QLineEdit):
            return False

        key = event.key()
        mods = event.modifiers()
        ch = resolve_shortcut_char(event)

        if (mods & Qt.KeyboardModifier.AltModifier) and key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.toggle_output_fullscreen()
            return True

        if mods & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.MetaModifier):
            if ch == "R":
                self.load_next_race_data()
                return True
            if ch == "X":
                self.close()
                return True
            return False

        if (mods & Qt.KeyboardModifier.ShiftModifier) and ch == "R":
            self.reset_tracker_now()
            return True

        if key == Qt.Key.Key_Space and self.config.get("source_type") == "file":
            self.toggle_pause()
            return True

        num_ch = resolve_number_shortcut(event)
        if num_ch is not None:
            if num_ch == "0":
                self.toggle_focus(None)
            else:
                self._on_rider_row_clicked(num_ch)
            return True
        if key == Qt.Key.Key_Escape:
            if self._swap_mode:
                self._swap_mode = False
                self._swap_first_num = None
                self._notify("ID 스왑 모드 취소")
            else:
                self.toggle_focus(None)
            return True

        shortcut_map = {
            "A": self.toggle_telemetry,
            "B": self.toggle_debug_bbox,
            "M": self.cycle_design_variant,
            "T": self.toggle_team_lines,
            "G": self.cycle_bg_mode,
            "H": self.toggle_overlays,
            "P": self.toggle_preview,
            "K": self.toggle_skyline_rail,
            "S": self.toggle_stabilize,
        }
        fn = shortcut_map.get(ch)
        if fn is not None:
            fn()
            return True
        return False

    # ------------------------------------------------------------------
    # Live Control Actions (Operator-only feedback — NEVER leaked on-air)
    # ------------------------------------------------------------------
    def _notify(self, msg: str):
        self.lbl_status.setText(msg)
        self.renderer.invalidate_layout_cache()
        self.preview_widget.update()
        self.output_window.video_widget.update()
        self.sync_controls()

    def sync_controls(self):
        cur_v = self.ui_state["design_variant"]
        for code, btn in self.preset_buttons.items():
            btn.setChecked(code == cur_v)

        cur_f = self.ui_state["focused_num"]
        muted = self.ui_state["muted_nums"]
        players = self.config.get("players", {})
        for idx in range(1, 8):
            num = str(idx)
            cid = PLAYER_CLASS_IDS[idx - 1]
            p_name = (players.get(cid, {}).get("text1") or f"{num}번").strip()
            btn = self.focus_buttons[num]
            btn.setText(f" {num}   {p_name}")
            btn.setChecked(num == cur_f or (self._swap_mode and num == self._swap_first_num))
            mbtn = self.rider_mute_buttons[num]
            is_m = num in muted
            mbtn.setChecked(is_m)
            mbtn.setText("숨김" if is_m else "표시")

        self.btn_swap_mode.setChecked(self._swap_mode)
        self.btn_team_lines.setChecked(self.ui_state["show_team_lines"])
        self.btn_telemetry.setChecked(self.ui_state["show_telemetry"])
        self.btn_skyline.setChecked(self.ui_state["skyline_rail"])
        self.btn_stabilize.setChecked(self.ui_state["stabilize_strong"])
        self.btn_stabilize.setText(
            "흔들림 억제: 강함 (S)" if self.ui_state["stabilize_strong"] else "흔들림 억제: 표준 (S)"
        )
        self.btn_overlay.setChecked(self.ui_state["show_overlays"])
        self.btn_overlay.setText("오버레이 ON (H)" if self.ui_state["show_overlays"] else "클린 피드 (H)")
        bg_labels = {"video": "배경: 영상 (G)", "chroma": "배경: 크로마 (G)", "alpha": "배경: 알파 (G)"}
        self.btn_bg_mode.setText(bg_labels.get(self.ui_state["bg_mode"], "배경: 영상 (G)"))

        self.btn_debug_bbox.setChecked(self.ui_state["show_debug_bbox"])
        self.btn_safe_guides.setChecked(self.ui_state["show_safe_guides"])
        self.btn_drag_lock.setChecked(bool(self.output_window.drag_locked))
        self.btn_drag_lock.setText("드래그 잠금" if self.output_window.drag_locked else "드래그 허용")

        pgm_on = self.output_window.isVisible() or (
            self.ui_state["bg_mode"] == "alpha" and self.alpha_sender.backend == "ndi"
        )
        self.btn_output_win.setText("송출 창 숨기기" if self.output_window.isVisible() else "송출 창 열기")
        if pgm_on:
            self.btn_tally.setText("● PGM LIVE")
            self.btn_tally.setStyleSheet(
                "background-color: rgba(239, 68, 68, 0.22); color: #fecaca;"
                "border: 1px solid rgba(239, 68, 68, 0.7); border-radius: 8px;"
                "font-size: 12px; font-weight: 800; padding: 0 10px;"
            )
        else:
            self.btn_tally.setText("● STANDBY")
            self.btn_tally.setStyleSheet(
                "background-color: rgba(245, 158, 11, 0.18); color: #fde68a;"
                "border: 1px solid rgba(245, 158, 11, 0.6); border-radius: 8px;"
                "font-size: 12px; font-weight: 800; padding: 0 10px;"
            )

        cur_r = self.lineup_manager.current_race()
        if cur_r:
            idx = self.lineup_manager.current_index + 1
            total = len(self.lineup_manager.races)
            self.lbl_race_title.setText(f"{cur_r['title']} ({idx}/{total})")

    def _on_rider_row_clicked(self, num: str):
        if self._swap_mode:
            if self._swap_first_num is None:
                self._swap_first_num = num
                self._notify(f"스왑 대상 선택: {num}번 ↔ 다른 번호를 클릭하세요")
            elif self._swap_first_num == num:
                self._swap_first_num = None
                self._notify("첫 번째 스왑 번호 선택 취소")
            else:
                a, b = self._swap_first_num, num
                self._swap_first_num = None
                self._swap_mode = False
                if self.thread:
                    self.thread.toggle_swap_pair(a, b)
                self.renderer.reset_smoothing()
                self._notify(f"{a}번 ↔ {b}번 수동 ID 스왑 적용")
            return
        self.toggle_focus(num)

    def toggle_swap_mode(self):
        self._swap_mode = not self._swap_mode
        self._swap_first_num = None
        self._notify("ID 스왑 모드 ON: 교환할 두 번호를 순서대로 클릭" if self._swap_mode else "ID 스왑 모드 OFF")

    def _apply_quick_confusion_swap(self):
        if not self._active_confusion_pair:
            return
        a, b = self._active_confusion_pair
        if self.thread:
            self.thread.toggle_swap_pair(a, b)
        self.renderer.reset_smoothing()
        self._dismissed_confusion = self._active_confusion_pair
        self.confusion_bar.hide()
        self._notify(f"혼동 쌍 {a}번 ↔ {b}번 즉시 스왑 완료")

    def _dismiss_confusion_alert(self):
        self._dismissed_confusion = self._active_confusion_pair
        self.confusion_bar.hide()

    def clear_manual_swaps(self):
        if self.thread:
            self.thread.clear_swaps()
        self.renderer.reset_smoothing()
        self.swap_banner.hide()
        self._notify("모든 수동 ID 스왑 초기화 완료")

    def toggle_rider_mute(self, num: str):
        muted = self.ui_state["muted_nums"]
        if num in muted:
            muted.remove(num)
            self._notify(f"{num}번 선수 태그 표시 복구")
        else:
            muted.add(num)
            self._notify(f"{num}번 선수 태그 일시 숨김 (Mute)")

    def set_design_variant(self, code: str):
        self.ui_state["design_variant"] = code
        if code == "B":
            self.ui_state["show_team_lines"] = True
        self._persist_settings()
        label = dict(self.VARIANT_ORDER).get(code, code)
        self._notify(f"디자인 모드: {label}")

    def cycle_design_variant(self):
        codes = [c for c, _ in self.VARIANT_ORDER]
        cur = self.ui_state["design_variant"]
        nxt = codes[(codes.index(cur) + 1) % len(codes)] if cur in codes else "A"
        self.set_design_variant(nxt)

    def toggle_focus(self, num):
        cur = self.ui_state["focused_num"]
        new_val = None if (num is None or cur == num) else num
        self.ui_state["focused_num"] = new_val
        self._notify(f"{new_val}번 선수 포커스" if new_val else "포커스 해제")

    def toggle_team_lines(self):
        self.ui_state["show_team_lines"] = not self.ui_state["show_team_lines"]
        self._notify("연대 연결선 ON" if self.ui_state["show_team_lines"] else "연대 연결선 OFF")

    def toggle_telemetry(self):
        self.ui_state["show_telemetry"] = not self.ui_state["show_telemetry"]
        self._notify("스퍼트 표시 ON" if self.ui_state["show_telemetry"] else "스퍼트 표시 OFF")

    def toggle_skyline_rail(self):
        self.ui_state["skyline_rail"] = not self.ui_state["skyline_rail"]
        self._persist_settings()
        self._notify("상단 스카이라인 레일 ON (Y축 고정)" if self.ui_state["skyline_rail"] else "상단 스카이라인 레일 OFF")

    def toggle_stabilize(self):
        self.ui_state["stabilize_strong"] = not self.ui_state["stabilize_strong"]
        self._persist_settings()
        self._notify(
            "자막 흔들림 억제: 강함 (방송형)" if self.ui_state["stabilize_strong"] else "자막 흔들림 억제: 표준"
        )

    def toggle_debug_bbox(self):
        self.ui_state["show_debug_bbox"] = not self.ui_state["show_debug_bbox"]
        self._notify("디버그 BBox ON (Preview 전용 · 본방 미노출)" if self.ui_state["show_debug_bbox"] else "디버그 BBox OFF")

    def toggle_safe_guides(self):
        self.ui_state["show_safe_guides"] = not self.ui_state["show_safe_guides"]
        self._persist_settings()
        self._notify("Title Safe 90% 가이드 ON (Preview 전용)" if self.ui_state["show_safe_guides"] else "안전 영역 가이드 OFF")

    def toggle_drag_lock(self):
        self.output_window.drag_locked = not self.output_window.drag_locked
        self._persist_settings()
        self._notify("송출 창 드래그 잠금 ON" if self.output_window.drag_locked else "송출 창 드래그 이동 허용")

    def route_output_to_selected_monitor(self):
        idx = self.combo_monitor.currentData()
        if idx is not None:
            self.output_window.move_to_screen(int(idx), fullscreen=True)
            self._notify(f"송출 창을 Monitor {int(idx) + 1} 풀스크린으로 이동했습니다")

    def reset_tracker_now(self):
        if self.thread:
            self.thread.request_reset(clear_swaps=False)
        self.renderer.reset_smoothing()
        self._notify("트래커·필터·자막 위치 즉시 초기화 (카메라 컷 대응)")

    def _on_conf_slider_changed(self, val: int):
        conf = val / 100.0
        self.lbl_conf_val.setText(f"{conf:.2f}")
        if self.thread:
            self.thread.set_conf_threshold(conf)
        self._persist_settings()

    def _on_smooth_slider_changed(self, val: int):
        scale = val / 100.0
        self.lbl_smooth_val.setText(f"{scale:.2f}x")
        if self.thread:
            self.thread.set_smoothing_scale(scale)
        self._persist_settings()

    def set_bg_mode(self, mode: str):
        prev_mode = self.ui_state["bg_mode"]
        self.ui_state["bg_mode"] = mode
        self._persist_settings()
        if (prev_mode == "alpha") != (mode == "alpha"):
            self.output_window.set_alpha_window_mode(mode == "alpha")
        if mode == "alpha":
            self._notify(self.alpha_sender.status_label())
        elif mode == "chroma":
            self._notify("크로마키 송출 배경 ON (#00B140)")
        else:
            self._notify("라이브 영상 모드")

    def cycle_bg_mode(self):
        order = ["video", "chroma", "alpha"]
        cur = self.ui_state["bg_mode"]
        nxt = order[(order.index(cur) + 1) % len(order)] if cur in order else "video"
        self.set_bg_mode(nxt)

    def toggle_overlays(self):
        self.ui_state["show_overlays"] = not self.ui_state["show_overlays"]
        self._notify("오버레이 표시" if self.ui_state["show_overlays"] else "클린 피드 (오버레이 숨김)")

    def toggle_preview(self):
        nxt = not self.preview_widget.preview_enabled
        self.preview_widget.set_preview_enabled(nxt)
        self.lbl_status.setText("미리보기 활성" if nxt else "미리보기 비활성 (우클릭으로 복원)")
        self.sync_controls()

    def toggle_output_window(self):
        if self.output_window.isVisible():
            self.output_window.hide()
        else:
            self.output_window.show()
            self.output_window.raise_()
        self.sync_controls()

    def toggle_output_fullscreen(self):
        if not self.output_window.isVisible():
            self.output_window.show()
        if self.output_window.isFullScreen():
            self.output_window.showNormal()
        else:
            self.output_window.showFullScreen()
        self.sync_controls()

    # --- Live Source Switching (without restarting Wizard!) ---
    def switch_video_file(self):
        fname, _ = QFileDialog.getOpenFileName(
            self, "영상 파일 선택", "", "Video Files (*.mp4 *.mxf *.mov *.avi *.mkv);;All Files (*)"
        )
        if not fname:
            return
        self._stop_recording_if_active()
        self.config["source_type"] = "file"
        self.config["source_path"] = fname
        self._start_tracking_thread(self.config)
        self._notify(f"영상 소스 전환: {os.path.basename(fname)}")

    def switch_capture_device(self):
        devices = scan_capture_devices()
        menu = QMenu(self)
        for dev_idx, dev_label in devices:
            act = QAction(dev_label, self)
            act.triggered.connect(lambda checked, i=dev_idx, l=dev_label: self._apply_capture_device(i, l))
            menu.addAction(act)
        menu.exec(self.btn_switch_cap.mapToGlobal(self.btn_switch_cap.rect().bottomLeft()))

    def _apply_capture_device(self, dev_idx: int, label: str):
        self._stop_recording_if_active()
        self.config["source_type"] = "capture"
        self.config["source_path"] = str(dev_idx)
        self._start_tracking_thread(self.config)
        self._notify(f"캡처카드 전환: {label}")

    # --- Manual Recording Toggle (Timestamped, never silently overwrites) ---
    def toggle_recording(self):
        if self.export_worker is not None:
            self._stop_recording_if_active()
            self._notify("녹화 중지 및 저장 완료")
            return

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        src = self.config.get("source_path", "live")
        base = os.path.splitext(os.path.basename(str(src)))[0] if self.config.get("source_type") == "file" else "live"
        out_path = str(BASE_DIR / f"output_{base}_{stamp}.mp4")
        self.export_worker = VideoExportWorker(out_path, self._video_fps, self._video_w, self._video_h)
        self.export_worker.start()
        self._rec_start_ts = time.perf_counter()
        self.btn_rec.setChecked(True)
        self.btn_rec.setStyleSheet(
            "background-color: rgba(239, 68, 68, 0.25); color: #fecaca;"
            "border: 1px solid rgba(239, 68, 68, 0.75); border-radius: 8px; font-weight: 700;"
        )
        self._notify(f"녹화 시작: {os.path.basename(out_path)}")

    def _stop_recording_if_active(self):
        if self.export_worker is not None:
            self.export_worker.stop()
            self.export_worker = None
        self._rec_start_ts = None
        self.btn_rec.setChecked(False)
        self.btn_rec.setStyleSheet("")
        self.btn_rec.setText("● REC 대기")

    # --- Race Lineup Management ---
    def _apply_race_lineup(self, race: dict, toast_prefix="라인업 전환"):
        if not race or not race.get("players"):
            return
        players = normalize_players_dict(race["players"])
        self.config["players"] = players
        self.config["player_team_data"] = process_team_data(players)
        self.config["race_no"] = race.get("race_no", 1)
        self.config["race_title"] = race.get("title", "경주")
        self.lbl_alliance_info.setText(_format_alliance_summary(players))
        if self.thread:
            self.thread.update_players(players)
            self.thread.request_reset(clear_swaps=True)
        self.renderer.reset_smoothing()
        self._notify(f"{toast_prefix}: {self.config['race_title']}")

    def load_prev_race_data(self):
        if len(self.lineup_manager.races) > 1:
            race = self.lineup_manager.prev_race()
            self._apply_race_lineup(race, "이전 경주")
        else:
            self._notify("등록된 이전 경주가 없습니다")

    def load_next_race_data(self):
        if len(self.lineup_manager.races) > 1:
            race = self.lineup_manager.next_race()
            self._apply_race_lineup(race, "다음 경주")
            return

        api_key = self.config.get("api_key") or os.environ.get("KSPO_API_KEY", "")
        if api_key:
            if self._api_worker is not None and self._api_worker.isRunning():
                self._notify("이미 API 출주표를 조회 중입니다...")
                return
            next_no = int(self.config.get("race_no", 1)) + 1
            r_date = self.config.get("race_date", "")
            self._notify(f"API로 {next_no}경주 출주표 불러오는 중...")
            self._api_worker = ApiFetchWorker(api_key, r_date, next_no)
            self._api_worker.fetched.connect(self._on_api_next_race_fetched)
            self._api_worker.failed.connect(lambda err: self._notify(f"API 조회 실패: {err}"))
            self._api_worker.start()
        else:
            self._notify("다음 경주 없음 · 출주표(웹)/API/JSON 불러오기를 사용하세요")

    def _on_api_next_race_fetched(self, race: dict):
        self.lineup_manager.races.append(race)
        self.lineup_manager.current_index = len(self.lineup_manager.races) - 1
        self._apply_race_lineup(race, "API 경주 로드")

    def open_live_edit(self):
        dlg = LiveEditDialog(self.config.get("players", {}), self)
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.result_players:
            self.lineup_manager.update_current_players(dlg.result_players)
            cur_r = self.lineup_manager.current_race()
            self._apply_race_lineup(cur_r, "선수 정보 수정됨")

    def load_json_schedule(self):
        fname, _ = QFileDialog.getOpenFileName(self, "경주 라인업 JSON 불러오기", "", "JSON Files (*.json)")
        if not fname:
            return
        try:
            race = self.lineup_manager.load_from_json(fname)
            self._apply_race_lineup(race, f"JSON 로드 ({len(self.lineup_manager.races)}경주)")
        except Exception as e:
            self._notify(f"JSON 오류: {e}")

    def open_kcycle_import(self):
        dlg = KcycleImportDialog(self)
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.fetched_races:
            self.lineup_manager.set_races(dlg.fetched_races)
            self.lineup_manager.current_index = dlg.selected_index
            cur_r = self.lineup_manager.current_race()
            self._apply_race_lineup(cur_r, f"출주표 로드 ({len(self.lineup_manager.races)}경주)")

    def open_api_import(self):
        dlg = ApiImportDialog(
            self,
            default_key=self.config.get("api_key", ""),
            default_date=self.config.get("race_date", ""),
            default_race_no=int(self.config.get("race_no", 1)),
        )
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.fetched_race:
            self.config["api_key"] = dlg.input_key.text().strip()
            self.config["race_date"] = dlg.input_date.text().strip()
            self._persist_settings()
            self.lineup_manager.races.append(dlg.fetched_race)
            self.lineup_manager.current_index = len(self.lineup_manager.races) - 1
            self._apply_race_lineup(dlg.fetched_race, "API 출주표 반영")

    # --- File Playback ---
    def toggle_pause(self):
        if self.config.get("source_type") != "file" or not self.thread:
            return
        paused = self.thread.toggle_pause()
        self.btn_play_pause.setChecked(paused)
        self.btn_play_pause.setText("재생 (Space)" if paused else "일시정지 (Space)")
        self._notify("일시정지" if paused else "재생 중")

    def set_playback_speed(self, speed: float):
        if self.thread:
            self.thread.set_playback_speed(speed)
        self._notify(f"재생 배속: {speed:g}x")

    def _on_seek_released(self):
        self._seeking = False
        if self.thread:
            self.thread.request_seek(self.seek_slider.value())
        self.renderer.reset_smoothing()

    def on_video_meta_ready(self, total_frames: int, fps: float, width: int, height: int):
        self._video_fps = fps if fps and fps > 1.0 else 30.0
        if width > 0 and height > 0:
            self._video_w, self._video_h = width, height
        self.alpha_sender.set_fps(self._video_fps)
        if total_frames > 0:
            self.seek_slider.setRange(0, total_frames)
            self.lbl_frame_counter.setText(f"0 / {total_frames}")

    def on_progress_updated(self, current_idx: int, total_frames: int):
        if not self._seeking:
            self.seek_slider.setValue(current_idx)
        self.lbl_frame_counter.setText(f"{current_idx} / {total_frames}")

    # --- Frame Consumer (Backpressure Latest-Packet Slot) ---
    def on_frame_ready(self):
        if self.thread is None:
            return
        pkt = self.thread.take_latest_packet()
        if pkt is None:
            return
        self._last_packet = pkt

        cv_img = pkt["frame"]
        bboxes = pkt["bboxes"]
        opacities = pkt["opacities"]
        telemetry = pkt["telemetry"]
        debug_boxes = pkt.get("debug_boxes")
        confused_pair = pkt.get("confused_pair")

        if pkt.get("scene_cut"):
            self.renderer.reset_smoothing()

        h, w, ch = cv_img.shape
        # Compute smoothed 1920x1080 logical layout ONCE per video frame
        self.renderer.update_layout(w, h, bboxes, self.ui_state, telemetry, advance_time=True)

        # Skip expensive BGR->RGB conversion when both preview & output are in non-video mode
        bg_mode = self.ui_state.get("bg_mode", "video")
        if bg_mode == "video" or self.preview_widget.preview_enabled:
            rgb_image = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
            qimg = QImage(rgb_image.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
        else:
            qimg = QImage(w, h, QImage.Format.Format_RGB888)

        self.preview_widget.update_frame(
            qimg, bboxes, opacities, telemetry, debug_boxes=debug_boxes, confused_pair=confused_pair
        )
        if self.output_window.isVisible():
            self.output_window.video_widget.update_frame(qimg, bboxes, opacities, telemetry)

        # Asynchronous NDI Straight RGBA push (never blocks GUI!)
        if bg_mode == "alpha" and self.alpha_sender.backend == "ndi":
            rgba_img = self.renderer.render_rgba_overlay(
                w, h, bboxes, opacities, dict(self.ui_state), telemetry
            )
            self.alpha_sender.send_qimage(rgba_img)

        # Optional manual recording (only when user clicked REC)
        if self.export_worker is not None and not self.btn_play_pause.isChecked():
            rendered_bgr = self.renderer.render_to_cv_frame(
                cv_img, bboxes, opacities, dict(self.ui_state), telemetry
            )
            self.export_worker.enqueue(rendered_bgr)

    # --- 3Hz Low-Overhead Engineering Diagnostics & Rider LED Updater ---
    def _poll_diagnostics(self):
        if self.thread is None:
            return
        d = self.thread.get_diagnostics()
        self.lbl_diag_fps.setText(f"FPS {d.get('fps', 0.0):.1f}")
        self.lbl_diag_ms.setText(f"추론 {d.get('infer_ms', 0.0):.1f}ms")
        self.lbl_diag_drop.setText(f"Drop {d.get('dropped_frames', 0)}")

        if self.alpha_sender.backend == "ndi" and self.ui_state.get("bg_mode") == "alpha":
            self.lbl_diag_ndi.setText(f"NDI {self.alpha_sender.ndi_fps:.0f}fps")
            self.lbl_diag_ndi.setStyleSheet("color: #86efac; font-size: 11px; font-weight: 700; padding: 0 4px;")
        else:
            self.lbl_diag_ndi.setText("NDI 대기" if self.alpha_sender.backend == "ndi" else "창 송출")
            self.lbl_diag_ndi.setStyleSheet("color: #94a3b8; font-size: 11px; font-weight: 600; padding: 0 4px;")

        if self._rec_start_ts is not None:
            elapsed = int(time.perf_counter() - self._rec_start_ts)
            mm, ss = divmod(elapsed, 60)
            self.btn_rec.setText(f"● REC {mm:02d}:{ss:02d}")

        # Update per-rider LED indicators
        r_status = d.get("rider_status") or {}
        led_colors = {"locked": "#22c55e", "extrap": "#f59e0b", "lost": "#475569"}
        for idx in range(1, 8):
            num = str(idx)
            cid = PLAYER_CLASS_IDS[idx - 1]
            st = r_status.get(cid, {}).get("state", "lost")
            self.rider_led_labels[num].setStyleSheet(f"color: {led_colors.get(st, '#475569')}; font-size: 12px;")

        # Update active manual swap banner
        swaps = d.get("active_swaps") or []
        if swaps:
            self.lbl_swap_status.setText("스왑 활성: " + ", ".join(f"{a}↔{b}" for a, b in swaps))
            self.swap_banner.show()
        else:
            self.swap_banner.hide()

        # Contextual 1-Click Confusion Recovery Bar
        cp = d.get("confused_pair")
        if cp and cp != self._dismissed_confusion:
            self._active_confusion_pair = cp
            self.lbl_confusion.setText(f"⚠ 혼동 의심: {cp[0]}번↔{cp[1]}번")
            self.confusion_bar.show()
        elif not cp:
            self._dismissed_confusion = None
            self.confusion_bar.hide()

    def closeEvent(self, event):
        self._closing = True
        self._persist_settings()
        if hasattr(self, "_diag_timer"):
            self._diag_timer.stop()
        if self.thread is not None:
            self.thread.stop()
        if self._api_worker is not None and self._api_worker.isRunning():
            self._api_worker.wait(1000)
        self._stop_recording_if_active()
        if self.alpha_sender is not None:
            self.alpha_sender.close()
        if self.output_window:
            self.output_window.hide()
            self.output_window.close()
        event.accept()

class Wizard(QWidget):
    PLAYERS = [
        ("1", "White", "1_white"),
        ("2", "Black", "2_black"),
        ("3", "Red", "3_red"),
        ("4", "Blue", "4_blue"),
        ("5", "Yellow", "5_yellow"),
        ("6", "Green", "6_green"),
        ("7", "Pink", "7_pink"),
    ]

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Keirin AI Tracker")
        self.resize(860, 640)
        self.setMinimumSize(760, 560)
        self.setStyleSheet(ATMOSPHERIC_QSS)

        self.config = {
            "source_type": "file",
            "source_path": "",
            "design_variant": "A",
            "players": {},
        }

        root = QVBoxLayout(self)
        root.setContentsMargins(32, 28, 32, 28)
        root.setSpacing(20)

        header = QHBoxLayout()
        brand = QLabel("Keirin AI Tracker")
        brand.setStyleSheet("color: #ffffff; font-size: 16px; font-weight: 700; letter-spacing: -0.2px;")
        header.addWidget(brand)
        header.addStretch()

        self.step_dots = []
        dots_layout = QHBoxLayout()
        dots_layout.setSpacing(8)
        for _ in range(3):
            dot = QFrame()
            dot.setFixedSize(28, 5)
            dots_layout.addWidget(dot)
            self.step_dots.append(dot)
        header.addLayout(dots_layout)
        root.addLayout(header)

        self.stack = QStackedWidget()
        root.addWidget(self.stack, 1)

        self.page1 = self.create_step1()
        self.page2 = self.create_step2()
        self.page3 = self.create_step3()

        self.stack.addWidget(self.page1)
        self.stack.addWidget(self.page2)
        self.stack.addWidget(self.page3)
        self.stack.currentChanged.connect(self._update_step_dots)

        self.stack.setCurrentIndex(0)
        self._update_step_dots(0)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()

        base = QLinearGradient(0, 0, w, h)
        base.setColorAt(0.0, QColor("#0b1326"))
        base.setColorAt(0.55, QColor("#111b36"))
        base.setColorAt(1.0, QColor("#060e20"))
        painter.fillRect(self.rect(), base)

        bloom1 = QRadialGradient(QPointF(w * 0.15, h * 0.12), max(w, h) * 0.55)
        bloom1.setColorAt(0.0, QColor(30, 58, 138, 105))
        bloom1.setColorAt(1.0, QColor(30, 58, 138, 0))
        painter.fillRect(self.rect(), bloom1)

        bloom2 = QRadialGradient(QPointF(w * 0.88, h * 0.20), max(w, h) * 0.50)
        bloom2.setColorAt(0.0, QColor(126, 34, 206, 72))
        bloom2.setColorAt(1.0, QColor(126, 34, 206, 0))
        painter.fillRect(self.rect(), bloom2)

        bloom3 = QRadialGradient(QPointF(w * 0.65, h * 0.92), max(w, h) * 0.45)
        bloom3.setColorAt(0.0, QColor(219, 39, 119, 46))
        bloom3.setColorAt(1.0, QColor(219, 39, 119, 0))
        painter.fillRect(self.rect(), bloom3)

    def _update_step_dots(self, idx):
        for i, dot in enumerate(self.step_dots):
            if i == idx:
                dot.setStyleSheet("background-color: #ffffff; border-radius: 2px;")
            elif i < idx:
                dot.setStyleSheet("background-color: #adc9eb; border-radius: 2px;")
            else:
                dot.setStyleSheet("background-color: rgba(255, 255, 255, 0.22); border-radius: 2px;")

    def create_step1(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 12, 0, 0)
        layout.setSpacing(20)

        title = QLabel("영상 소스를 선택하세요")
        title.setObjectName("TitleLabel")
        subtitle = QLabel("실시간 캡처 보드 피드 또는 경기 영상 파일을 불러와 OBS 라이브 제어창을 엽니다.")
        subtitle.setObjectName("SubtitleLabel")
        layout.addWidget(title)
        layout.addWidget(subtitle)
        layout.addSpacing(8)

        cards = QHBoxLayout()
        cards.setSpacing(16)

        # Capture Card glass container with device picker
        capture_box = QFrame()
        capture_box.setObjectName("DockPanel")
        cap_layout = QVBoxLayout(capture_box)
        cap_layout.setContentsMargins(20, 20, 20, 20)
        cap_layout.setSpacing(12)

        cap_title = QLabel("Blackmagic / Capture Card")
        cap_title.setStyleSheet("color: #ffffff; font-size: 17px; font-weight: 600;")
        cap_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        cap_sub = QLabel("실시간 라이브 중계 입력 장치 선택")
        cap_sub.setObjectName("SubtitleLabel")
        cap_sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        cap_layout.addStretch()
        cap_layout.addWidget(cap_title)
        cap_layout.addWidget(cap_sub)

        dev_row = QHBoxLayout()
        dev_row.setSpacing(8)
        self.capture_combo = QComboBox()
        for idx, label in [(0, "Capture Device #0 (기본)"), (1, "Capture Device #1"), (2, "Capture Device #2")]:
            self.capture_combo.addItem(label, idx)
        dev_row.addWidget(self.capture_combo, 1)

        btn_rescan = QPushButton("스캔")
        btn_rescan.setObjectName("ToggleBtn")
        btn_rescan.setFixedWidth(56)
        btn_rescan.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_rescan.clicked.connect(self._populate_capture_devices)
        dev_row.addWidget(btn_rescan)
        cap_layout.addLayout(dev_row)

        btn_capture = QPushButton("캡처 장치 연결")
        btn_capture.setObjectName("PrimaryBtn")
        btn_capture.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_capture.clicked.connect(lambda: self.select_source("capture"))
        cap_layout.addWidget(btn_capture)
        cap_layout.addStretch()
        cards.addWidget(capture_box, 1)

        btn_file = QPushButton("Video File (MP4 · MOV · MXF)\n\n저장된 경기 영상 분석 및 출력")
        btn_file.setObjectName("GlassCardBtn")
        btn_file.setMinimumHeight(230)
        btn_file.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_file.clicked.connect(self.select_file)
        cards.addWidget(btn_file, 1)

        layout.addLayout(cards)
        layout.addStretch()

        if os.path.exists(SAMPLE_PREVIEW_IMAGE):
            preview_row = QHBoxLayout()
            preview_row.addStretch()
            btn_preview = QPushButton("샘플 경기 이미지로 HUD 미리보기")
            btn_preview.setObjectName("GhostBtn")
            btn_preview.setCursor(Qt.CursorShape.PointingHandCursor)
            btn_preview.clicked.connect(self.select_sample_preview)
            preview_row.addWidget(btn_preview)
            preview_row.addStretch()
            layout.addLayout(preview_row)

        return page

    def _populate_capture_devices(self):
        self.capture_combo.clear()
        for idx, label in scan_capture_devices():
            self.capture_combo.addItem(label, idx)

    def select_source(self, s_type):
        self.config["source_type"] = s_type
        if s_type == "capture":
            idx = self.capture_combo.currentData()
            self.config["source_path"] = int(idx) if idx is not None else 0
        self.stack.setCurrentIndex(1)

    def select_file(self):
        fname, _ = QFileDialog.getOpenFileName(
            self, "Open Video", "", "Video Files (*.mp4 *.mov *.avi *.mxf)"
        )
        if fname:
            self.config["source_type"] = "file"
            self.config["source_path"] = fname
            self.stack.setCurrentIndex(1)

    def select_sample_preview(self):
        self.config["source_type"] = "preview"
        self.config["source_path"] = os.path.abspath(SAMPLE_PREVIEW_IMAGE)
        for btn, _ in self.player_toggles:
            btn.setChecked(True)
        self.stack.setCurrentIndex(1)

    def create_step2(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 12, 0, 0)
        layout.setSpacing(18)

        title = QLabel("추적 선수 및 오버레이 디자인")
        title.setObjectName("TitleLabel")
        subtitle = QLabel("경기에 출전하는 번호와 방송 그래픽 프리셋을 선택하세요.")
        subtitle.setObjectName("SubtitleLabel")
        layout.addWidget(title)
        layout.addWidget(subtitle)

        p_head = QHBoxLayout()
        p_lbl = QLabel("추적 선수 선택 (1–7번)")
        p_lbl.setObjectName("SectionLabel")
        p_head.addWidget(p_lbl)
        p_head.addStretch()

        btn_all = QPushButton("전체 선택")
        btn_all.setObjectName("SmallLinkBtn")
        btn_all.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_all.clicked.connect(lambda: self._set_all_players(True))
        btn_none = QPushButton("선택 해제")
        btn_none.setObjectName("SmallLinkBtn")
        btn_none.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_none.clicked.connect(lambda: self._set_all_players(False))
        p_head.addWidget(btn_all)
        p_head.addWidget(btn_none)
        layout.addLayout(p_head)

        pills_row = QHBoxLayout()
        pills_row.setSpacing(10)
        self.player_toggles = []

        for num, color_name, class_id in self.PLAYERS:
            rgb = KEIRIN_COLORS[num]
            btn = QPushButton(f"{num}\n{color_name}")
            btn.setCheckable(True)
            btn.setMinimumHeight(68)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setChecked(True)

            border_rgb = f"rgb({rgb[0]}, {rgb[1]}, {rgb[2]})"
            tint_rgba = f"rgba({rgb[0]}, {rgb[1]}, {rgb[2]}, 0.24)"
            if num == "2":
                border_rgb = "rgba(255, 255, 255, 0.72)"
                tint_rgba = "rgba(255, 255, 255, 0.14)"

            btn.setStyleSheet(f"""
                QPushButton {{
                    background-color: rgba(255, 255, 255, 0.06);
                    border: 1px solid rgba(255, 255, 255, 0.14);
                    border-radius: 16px;
                    color: #c4c7c8;
                    font-size: 13px;
                    font-weight: 600;
                }}
                QPushButton:hover {{
                    background-color: rgba(255, 255, 255, 0.12);
                    color: #ffffff;
                }}
                QPushButton:checked {{
                    background-color: {tint_rgba};
                    border: 2px solid {border_rgb};
                    color: #ffffff;
                    font-weight: 700;
                }}
            """)
            self.player_toggles.append((btn, class_id))
            pills_row.addWidget(btn)

        layout.addLayout(pills_row)
        layout.addSpacing(6)

        d_lbl = QLabel("오버레이 프리셋")
        d_lbl.setObjectName("SectionLabel")
        layout.addWidget(d_lbl)

        seg_frame = QFrame()
        seg_frame.setObjectName("SegmentedBar")
        seg_layout = QHBoxLayout(seg_frame)
        seg_layout.setContentsMargins(6, 6, 6, 6)
        seg_layout.setSpacing(6)

        self.design_group = QButtonGroup(page)
        self.design_group.setExclusive(True)
        self.design_map = {}

        for code, text in [
            ("A", "TV 방송형 · 고대비 대형"),
            ("B", "팀 연대형 · 훈련지 배지"),
            ("G", "트랙 링 · 바닥 AR"),
        ]:
            b = QPushButton(text)
            b.setCheckable(True)
            b.setProperty("segment", True)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            if code == "A":
                b.setChecked(True)
            self.design_group.addButton(b)
            self.design_map[b] = code
            seg_layout.addWidget(b)

        layout.addWidget(seg_frame)
        layout.addStretch()

        footer = QHBoxLayout()
        btn_back = QPushButton("이전")
        btn_back.setObjectName("GhostBtn")
        btn_back.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_back.clicked.connect(lambda: self.stack.setCurrentIndex(0))

        btn_next = QPushButton("다음 단계")
        btn_next.setObjectName("PrimaryBtn")
        btn_next.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_next.clicked.connect(self.validate_step2)

        footer.addWidget(btn_back)
        footer.addStretch()
        footer.addWidget(btn_next)
        layout.addLayout(footer)

        return page

    def _set_all_players(self, checked: bool):
        for btn, _ in self.player_toggles:
            btn.setChecked(checked)

    def validate_step2(self):
        selected_players = [cid for btn, cid in self.player_toggles if btn.isChecked()]
        if not selected_players:
            selected_players = ["1_white"]

        self.config["design_variant"] = self.design_map.get(self.design_group.checkedButton(), "A")

        self.build_step3(selected_players)
        self.stack.setCurrentIndex(2)

    def create_step3(self):
        return QWidget()

    def build_step3(self, selected_players):
        if self.page3.layout():
            QWidget().setLayout(self.page3.layout())

        layout = QVBoxLayout(self.page3)
        layout.setContentsMargins(0, 12, 0, 0)
        layout.setSpacing(16)

        title_row = QHBoxLayout()
        title = QLabel("선수 정보 입력")
        title.setObjectName("TitleLabel")
        title_row.addWidget(title)
        title_row.addStretch()

        btn_kcycle_in = QPushButton("출주표 자동 불러오기 (kcycle)")
        btn_kcycle_in.setObjectName("PrimaryBtn")
        btn_kcycle_in.setMinimumHeight(34)
        btn_kcycle_in.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_kcycle_in.clicked.connect(self._wizard_load_kcycle)

        btn_paste_in = QPushButton("텍스트 붙여넣기")
        btn_paste_in.setObjectName("ToggleBtn")
        btn_paste_in.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_paste_in.clicked.connect(self._wizard_paste_text)

        btn_json_in = QPushButton("JSON 불러오기")
        btn_json_in.setObjectName("ToggleBtn")
        btn_json_in.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_json_in.clicked.connect(self._wizard_load_json)

        btn_json_out = QPushButton("JSON 저장")
        btn_json_out.setObjectName("ToggleBtn")
        btn_json_out.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_json_out.clicked.connect(self._wizard_save_json)

        title_row.addWidget(btn_kcycle_in)
        title_row.addWidget(btn_paste_in)
        title_row.addWidget(btn_json_in)
        title_row.addWidget(btn_json_out)
        layout.addLayout(title_row)

        subtitle = QLabel("이름, 보조 정보(등급·전법·기수), 훈련지를 입력하세요. 같은 훈련지가 2명 이상일 때만 느슨한 연대로 자동 표시됩니다 ('개인' 제외).")
        subtitle.setObjectName("SubtitleLabel")
        layout.addWidget(subtitle)

        self.lbl_wizard_alliance = QLabel("")
        self.lbl_wizard_alliance.setStyleSheet(
            "color: #adc9eb; background-color: rgba(173, 201, 235, 0.10);"
            "border: 1px solid rgba(173, 201, 235, 0.28); border-radius: 10px; padding: 6px 12px; font-size: 12px; font-weight: 600;"
        )
        layout.addWidget(self.lbl_wizard_alliance)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll_content = QWidget()
        scroll_layout = QVBoxLayout(scroll_content)
        scroll_layout.setContentsMargins(0, 4, 8, 4)
        scroll_layout.setSpacing(10)

        self.player_inputs = {}
        sample_defaults = {
            "1_white": ("김선두", "특선 · 선행", "창원의창"),
            "2_black": ("이마크", "특선 · 추입", "창원의창"),
            "3_red": ("박젖히", "우수 · 젖히기", "동서울"),
            "4_blue": ("최라인", "우수 · 마크", "동서울"),
            "5_yellow": ("정스피", "특선 · 자력", "개인"),
            "6_green": ("한추입", "우수 · 추입", "수성"),
            "7_pink": ("윤피니", "선발 · 마크", "개인"),
        }
        is_preview = (self.config.get("source_type") == "preview")

        for p_id in selected_players:
            rank_num = p_id.split("_")[0]
            rgb = KEIRIN_COLORS.get(rank_num, (173, 201, 235))
            is_bright = (rgb[0] * 299 + rgb[1] * 587 + rgb[2] * 114) / 1000 > 145
            txt_col = "#0f172a" if is_bright else "#ffffff"
            rim = "2px solid rgba(255,255,255,0.75)" if rank_num == "2" else "1px solid rgba(255,255,255,0.25)"

            row_widget = QFrame()
            row_widget.setStyleSheet(
                "QFrame { background-color: rgba(255, 255, 255, 0.06);"
                "border: 1px solid rgba(255, 255, 255, 0.12);"
                "border-radius: 16px; }"
            )
            row = QHBoxLayout(row_widget)
            row.setContentsMargins(14, 10, 14, 10)
            row.setSpacing(12)

            badge = QLabel(rank_num)
            badge.setFixedSize(36, 36)
            badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
            badge.setStyleSheet(
                f"background-color: rgb({rgb[0]}, {rgb[1]}, {rgb[2]});"
                f"color: {txt_col};"
                f"border: {rim};"
                "border-radius: 18px;"
                "font-size: 15px; font-weight: 700;"
            )
            row.addWidget(badge)

            txt1 = QLineEdit()
            txt1.setMaxLength(6)
            txt1.setPlaceholderText("선수 이름 (예: 홍길동)")

            txt2 = QLineEdit()
            txt2.setPlaceholderText("보조 정보 (예: 특선 · 선행)")

            team_input = QLineEdit()
            team_input.setPlaceholderText("훈련지 (예: 부산, 창원, 서울개인)")
            team_input.textChanged.connect(self._update_wizard_alliance_banner)

            if is_preview and p_id in sample_defaults:
                d_name, d_info, d_team = sample_defaults[p_id]
                txt1.setText(d_name)
                txt2.setText(d_info)
                team_input.setText(d_team)

            row.addWidget(txt1, 2)
            row.addWidget(txt2, 3)
            row.addWidget(team_input, 2)

            scroll_layout.addWidget(row_widget)
            self.player_inputs[p_id] = {
                "txt1": txt1,
                "txt2": txt2,
                "team": team_input,
            }

        scroll_layout.addStretch()
        scroll.setWidget(scroll_content)
        layout.addWidget(scroll, 1)
        self._update_wizard_alliance_banner()

        footer = QHBoxLayout()
        btn_back = QPushButton("이전")
        btn_back.setObjectName("GhostBtn")
        btn_back.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_back.clicked.connect(lambda: self.stack.setCurrentIndex(1))

        btn_start = QPushButton("START LIVE CONTROL")
        btn_start.setObjectName("PrimaryBtn")
        btn_start.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_start.clicked.connect(self.start_tracking)

        footer.addWidget(btn_back)
        footer.addStretch()
        footer.addWidget(btn_start)
        layout.addLayout(footer)

    def _update_wizard_alliance_banner(self):
        if hasattr(self, "lbl_wizard_alliance") and hasattr(self, "player_inputs"):
            self.lbl_wizard_alliance.setText(_format_alliance_summary(self._collect_step3_players()))

    def _fill_step3_inputs(self, players_dict: dict):
        for p_id, inputs in self.player_inputs.items():
            if p_id in players_dict:
                info = players_dict[p_id]
                inputs["txt1"].setText(info.get("text1", ""))
                inputs["txt2"].setText(info.get("text2", ""))
                inputs["team"].setText(info.get("team_name", "개인"))
        self._update_wizard_alliance_banner()

    def _wizard_apply_races(self, races: list, selected_index: int = 0):
        if not races:
            return
        idx = max(0, min(selected_index, len(races) - 1))
        chosen = races[idx]
        self.config["races"] = races
        self.config["race_start_index"] = idx
        self.config["race_no"] = chosen.get("race_no", 1)
        self.config["race_title"] = chosen.get("title", "1경주")
        loaded_ids = [pid for pid in PLAYER_CLASS_IDS if pid in chosen["players"]]
        if loaded_ids:
            for btn, cid in self.player_toggles:
                btn.setChecked(cid in loaded_ids)
            if set(loaded_ids) != set(self.player_inputs.keys()):
                self.build_step3(loaded_ids)
        self._fill_step3_inputs(chosen["players"])

    def _wizard_load_kcycle(self):
        dlg = KcycleImportDialog(self)
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.fetched_races:
            self._wizard_apply_races(dlg.fetched_races, dlg.selected_index)

    def _wizard_paste_text(self):
        dlg = PasteLineupDialog(self)
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.parsed_races:
            self._wizard_apply_races(dlg.parsed_races, 0)

    def _collect_step3_players(self) -> dict:
        out = {}
        for p_id, inputs in self.player_inputs.items():
            out[p_id] = {
                "text1": inputs["txt1"].text().strip(),
                "text2": inputs["txt2"].text().strip(),
                "team_name": inputs["team"].text().strip() or "개인",
            }
        return out

    def _wizard_load_json(self):
        fname, _ = QFileDialog.getOpenFileName(self, "경주 라인업 JSON 불러오기", "", "JSON Files (*.json)")
        if not fname:
            return
        try:
            mgr = RaceLineupManager()
            first_race = mgr.load_from_json(fname)
            self.config["races"] = mgr.races
            self.config["race_no"] = first_race.get("race_no", 1)
            self.config["race_title"] = first_race.get("title", "1경주")
            # Rebuild step 3 if JSON contains players not currently shown
            loaded_ids = [pid for pid in PLAYER_CLASS_IDS if pid in first_race["players"]]
            if loaded_ids:
                for btn, cid in self.player_toggles:
                    btn.setChecked(cid in loaded_ids)
                if set(loaded_ids) != set(self.player_inputs.keys()):
                    self.build_step3(loaded_ids)
            self._fill_step3_inputs(first_race["players"])
        except Exception as e:
            QMessageBox.warning(self, "JSON 불러오기 오류", str(e))

    def _wizard_save_json(self):
        fname, _ = QFileDialog.getSaveFileName(self, "경주 라인업 JSON 저장", "races.json", "JSON Files (*.json)")
        if not fname:
            return
        try:
            players = self._collect_step3_players()
            mgr = RaceLineupManager(self.config.get("races") or [{"race_no": 1, "title": "1경주", "players": players}])
            mgr.update_current_players(players)
            mgr.save_to_json(fname)
        except Exception as e:
            QMessageBox.warning(self, "JSON 저장 오류", str(e))

    def _wizard_load_api(self):
        dlg = ApiImportDialog(
            self,
            default_key=self.config.get("api_key", ""),
            default_date=self.config.get("race_date", ""),
            default_race_no=int(self.config.get("race_no", 1)),
        )
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.fetched_race:
            self.config["api_key"] = dlg.input_key.text().strip()
            self.config["race_date"] = dlg.input_date.text().strip()
            self.config["race_no"] = dlg.fetched_race.get("race_no", 1)
            self.config["race_title"] = dlg.fetched_race.get("title", "경주")
            self.config["races"] = [dlg.fetched_race]
            loaded_ids = [pid for pid in PLAYER_CLASS_IDS if pid in dlg.fetched_race["players"]]
            if loaded_ids:
                for btn, cid in self.player_toggles:
                    btn.setChecked(cid in loaded_ids)
                if set(loaded_ids) != set(self.player_inputs.keys()):
                    self.build_step3(loaded_ids)
            self._fill_step3_inputs(dlg.fetched_race["players"])

    def start_tracking(self):
        self.config["players"] = self._collect_step3_players()
        if self.config.get("races"):
            idx = int(self.config.get("race_start_index", 0))
            if 0 <= idx < len(self.config["races"]):
                self.config["races"][idx]["players"] = dict(self.config["players"])
        self.config["player_team_data"] = process_team_data(self.config["players"])
        self.close()

        self.control_panel = ControlPanelWindow(self.config)
        self.control_panel.show()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    wizard = Wizard()
    wizard.show()
    sys.exit(app.exec())
