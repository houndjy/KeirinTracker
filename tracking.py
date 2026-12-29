import cv2
import math
import os
from pathlib import Path
import queue
import sys
import threading
import time
import traceback
import numpy as np
import torch
from ultralytics import YOLO

from PyQt6.QtCore import QThread, pyqtSignal
from race_data import is_solo_training_ground, PLAYER_CLASS_IDS

BASE_DIR = Path(__file__).resolve().parent

CONFUSION_PAIRS = (("3_red", "7_pink"), ("1_white", "5_yellow"))


class LowPassFilter:
    def __init__(self, alpha):
        self.alpha = alpha
        self.y = None
        self.s = None

    def filter(self, value, alpha=None):
        if alpha is not None:
            self.alpha = alpha
        if self.y is None:
            s = value
        else:
            s = self.alpha * value + (1.0 - self.alpha) * self.s
        self.y = value
        self.s = s
        return s


class OneEuroFilter:
    def __init__(self, min_cutoff=1.0, beta=0.007, d_cutoff=1.0):
        self.first_time = True
        self.x_filter = LowPassFilter(1.0)
        self.dx_filter = LowPassFilter(1.0)
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._timestamp = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def process(self, x, timestamp):
        if self.first_time:
            self.first_time = False
            self._timestamp = timestamp
            self.dx = np.zeros_like(x)
            self.dx_filter.filter(self.dx, 1.0)
            return self.x_filter.filter(x, 1.0)

        dt = max(1e-3, timestamp - self._timestamp)
        self._timestamp = timestamp

        dx = (x - self.x_filter.y) / dt
        edx = self.dx_filter.filter(dx, self._alpha(self.d_cutoff, dt))
        cutoff = self.min_cutoff + self.beta * np.abs(edx)
        alpha = self._alpha(cutoff, dt)
        return self.x_filter.filter(x, alpha)


def select_inference_device(preferred: str = "auto") -> tuple[str, bool]:
    """Select best available device (cuda -> mps -> cpu) and FP16 flag."""
    pref = (preferred or "auto").strip().lower()
    if pref == "cuda" and torch.cuda.is_available():
        return ("cuda", True)
    if pref == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return ("mps", False)
    if pref == "cpu":
        return ("cpu", False)
    if torch.cuda.is_available():
        return ("cuda", True)
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return ("mps", False)
    return ("cpu", False)


def validate_model_schema(model) -> list[str]:
    """Verify loaded YOLO model exposes expected Keirin class names."""
    names = getattr(model, "names", {})
    if isinstance(names, dict):
        values = set(names.values())
    else:
        values = set(names or [])
    missing = [cid for cid in PLAYER_CLASS_IDS if cid not in values]
    if missing:
        print(f"[KeirinTracker] Warning: model missing expected classes: {missing}")
    return missing


def process_team_data(player_config):
    """
    Group riders by shared training ground (훈련지) under Keirin 'loose alliance' rules:
    - '개인' or any name containing '개인' (e.g. '서울개인') is never grouped.
    - Only training grounds shared by 2+ riders in the race get is_shared=True and a badge shape.
    - Solo training grounds (count == 1) keep their name for subtle display without cluttering overlays.
    """
    player_team_data = {}
    counts = {}
    order = []

    for p_info in player_config.values():
        tg = (p_info.get("team_name") or "개인").strip() or "개인"
        if not is_solo_training_ground(tg):
            counts[tg] = counts.get(tg, 0) + 1
            if tg not in order:
                order.append(tg)

    shape_pool = ["circle", "square", "triangle"]
    shared_map = {}
    shape_idx = 0
    for tg in order:
        if counts.get(tg, 0) >= 2:
            shape = shape_pool[shape_idx % len(shape_pool)]
            shape_idx += 1
            shared_map[tg] = {
                "team_name": tg,
                "team_abbr": tg[:3],
                "team_shape": shape,
                "is_shared": True,
                "group_size": counts[tg],
            }

    for p_id, p_info in player_config.items():
        tg = (p_info.get("team_name") or "개인").strip() or "개인"
        if tg in shared_map:
            player_team_data[p_id] = dict(shared_map[tg])
        elif is_solo_training_ground(tg):
            player_team_data[p_id] = {
                "team_name": tg,
                "team_abbr": "개인",
                "team_shape": "diamond",
                "is_shared": False,
                "group_size": 1,
            }
        else:
            player_team_data[p_id] = {
                "team_name": tg,
                "team_abbr": tg[:3],
                "team_shape": "none",
                "is_shared": False,
                "group_size": 1,
            }

    return player_team_data


def _is_preferred_capture_card(name: str) -> bool:
    low = (name or "").lower()
    return any(k in low for k in ("elgato", "hd60", "cam link", "blackmagic", "capture", "obs", "avermedia"))


def scan_capture_devices(max_index: int = 6):
    """
    Enumerate available capture devices with real hardware names (e.g. 'Elgato HD60 X').
    Prioritizes dedicated capture cards at the top of the list.
    """
    devices = []
    try:
        from PyQt6.QtMultimedia import QMediaDevices
        inputs = QMediaDevices.videoInputs()
        for idx, dev in enumerate(inputs):
            desc = (dev.description() or f"Capture Device #{idx}").strip()
            tag = " [캡처카드]" if _is_preferred_capture_card(desc) else ""
            devices.append((idx, f"#{idx} · {desc}{tag}"))
    except Exception:
        devices = []

    if not devices:
        backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
        for idx in range(max_index):
            cap = cv2.VideoCapture(idx, backend)
            if cap is not None:
                if cap.isOpened():
                    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    label = f"Capture Device #{idx} ({w}x{h})" if (w > 0 and h > 0) else f"Capture Device #{idx}"
                    devices.append((idx, label))
                cap.release()

    if not devices:
        devices.append((0, "Default Capture Device #0"))
    else:
        devices.sort(key=lambda item: (0 if _is_preferred_capture_card(item[1]) else 1, item[0]))

    return devices


class KeirinTrackerCore:
    """
    Pure-Python Keirin lightweight tracker (shared by live GUI & headless batch CLI):
    - Uses YOLO predict() directly (no BoT-SORT overhead / threshold conflict)
    - Spatial continuity matching per unique Keirin uniform class (1_white..7_pink)
    - Automatic camera scene-cut detection -> instant filter/velocity reset
    - Manual operator ID swap map (e.g., 3_red <-> 7_pink)
    - Confusion-pair detection (3<->7, 1<->5) for Preview-only 1-click operator recovery
    - Axis-separated OneEuroFilter (responsive X, heavily damped Y)
    - Rank-free spurt acceleration detection
    """

    MAX_EXTRAPOLATE_FRAMES = 5
    MAX_FADE_FRAMES = 10
    CUT_DIFF_THRESHOLD = 42.0

    def __init__(self, conf_thresh: float = 0.22, smoothing_scale: float = 1.0):
        self.conf_thresh = float(conf_thresh)
        self.smoothing_scale = float(smoothing_scale)
        self.base_min_cutoff = np.array([0.45, 0.16, 0.45, 0.22], dtype=float)
        self.base_beta = np.array([0.005, 0.001, 0.005, 0.0015], dtype=float)

        self.filters = {}
        self.history_bboxes = {}
        self.velocities = {}
        self.missing_frames = {}
        self._ema_speed = {}
        self._prev_thumb = None
        self.swap_map = {}  # {detected_class_id: mapped_class_id}
        self._cut_cooldown = 0

    def reset(self, clear_swaps: bool = False):
        self.filters.clear()
        self.history_bboxes.clear()
        self.velocities.clear()
        self.missing_frames.clear()
        self._ema_speed.clear()
        self._prev_thumb = None
        if clear_swaps:
            self.swap_map.clear()

    def set_smoothing_scale(self, scale: float):
        self.smoothing_scale = max(0.35, min(2.2, float(scale)))
        new_cutoff = self.base_min_cutoff * self.smoothing_scale
        for flt in self.filters.values():
            flt.min_cutoff = new_cutoff

    def toggle_swap_pair(self, num_a: str, num_b: str):
        """Toggle symmetric ID swap between two bib numbers (e.g. '3' and '7')."""
        cid_a = next((c for c in PLAYER_CLASS_IDS if c.startswith(f"{num_a}_")), None)
        cid_b = next((c for c in PLAYER_CLASS_IDS if c.startswith(f"{num_b}_")), None)
        if not cid_a or not cid_b or cid_a == cid_b:
            return
        if self.swap_map.get(cid_a) == cid_b and self.swap_map.get(cid_b) == cid_a:
            self.swap_map.pop(cid_a, None)
            self.swap_map.pop(cid_b, None)
        else:
            # Clean any prior swap involving cid_a or cid_b
            for k in list(self.swap_map.keys()):
                if k in (cid_a, cid_b) or self.swap_map[k] in (cid_a, cid_b):
                    self.swap_map.pop(k, None)
            self.swap_map[cid_a] = cid_b
            self.swap_map[cid_b] = cid_a
        # Reset swapped riders' filters so they snap cleanly without trailing streaks
        for cid in (cid_a, cid_b):
            self.filters.pop(cid, None)
            self.history_bboxes.pop(cid, None)
            self.velocities.pop(cid, None)
            self.missing_frames.pop(cid, None)

    def clear_swaps(self):
        self.swap_map.clear()
        self.reset(clear_swaps=False)

    def active_swap_pairs(self) -> list[tuple[str, str]]:
        seen = set()
        pairs = []
        for k, v in self.swap_map.items():
            a, b = sorted((k.split("_")[0], v.split("_")[0]))
            if (a, b) not in seen and a != b:
                seen.add((a, b))
                pairs.append((a, b))
        return pairs

    def _detect_scene_cut(self, frame_bgr: np.ndarray) -> bool:
        """Fast 64x36 grayscale frame-diff scene cut detector for broadcast camera switches."""
        if self._cut_cooldown > 0:
            self._cut_cooldown -= 1
        small = cv2.resize(frame_bgr, (64, 36), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if self._prev_thumb is None:
            self._prev_thumb = gray
            return False
        diff = float(np.mean(np.abs(gray - self._prev_thumb)))
        self._prev_thumb = gray
        if diff >= self.CUT_DIFF_THRESHOLD and self._cut_cooldown == 0:
            self._cut_cooldown = 8
            return True
        return False

    def _calculate_spurt(self, filtered_bboxes: dict) -> dict:
        if not filtered_bboxes:
            return {}
        scales = [max(40.0, float(b[2] - b[0])) for b in filtered_bboxes.values()]
        bike_len_px = max(40.0, sum(scales) / len(scales))

        speeds = {}
        for p_id in filtered_bboxes.keys():
            vel = self.velocities.get(p_id)
            if vel is not None:
                vx = float((vel[0] + vel[2]) * 0.5)
                vy = float((vel[1] + vel[3]) * 0.5)
                raw_spd = math.hypot(vx, vy)
            else:
                raw_spd = 0.0
            prev_spd = self._ema_speed.get(p_id, raw_spd)
            ema_spd = 0.25 * raw_spd + 0.75 * prev_spd
            self._ema_speed[p_id] = ema_spd
            speeds[p_id] = ema_spd

        pack_avg = sum(speeds.values()) / max(1, len(speeds))
        spurt_thresh = max(1.8, bike_len_px * 0.032)

        telemetry = {}
        for p_id in filtered_bboxes.keys():
            delta_v = speeds[p_id] - pack_avg
            is_spurt = (delta_v > spurt_thresh) and (len(filtered_bboxes) >= 2)
            intensity = max(0.0, min(1.0, (delta_v - spurt_thresh * 0.5) / (spurt_thresh * 2.0))) if is_spurt else 0.0
            telemetry[p_id] = {
                "spurt": is_spurt,
                "spurt_intensity": intensity,
            }
        return telemetry

    @staticmethod
    def _bbox_iou(a: np.ndarray, b: np.ndarray) -> float:
        ix1 = max(float(a[0]), float(b[0]))
        iy1 = max(float(a[1]), float(b[1]))
        ix2 = min(float(a[2]), float(b[2]))
        iy2 = min(float(a[3]), float(b[3]))
        iw = max(0.0, ix2 - ix1)
        ih = max(0.0, iy2 - iy1)
        inter = iw * ih
        if inter <= 0.0:
            return 0.0
        area_a = max(1.0, float(a[2] - a[0]) * float(a[3] - a[1]))
        area_b = max(1.0, float(b[2] - b[0]) * float(b[3] - b[1]))
        return inter / (area_a + area_b - inter)

    def _detect_confusion_pair(self, raw_bboxes: dict, raw_confs: dict, frame_w: int) -> tuple | None:
        """Detect when known color-confusion pairs (3<->7, 1<->5) are overlapping with uncertain confidence."""
        near_px = max(75.0, frame_w * 0.065)
        for cid_a, cid_b in CONFUSION_PAIRS:
            if cid_a not in raw_bboxes or cid_b not in raw_bboxes:
                continue
            ba, bb = raw_bboxes[cid_a], raw_bboxes[cid_b]
            ca, cb = raw_confs.get(cid_a, 1.0), raw_confs.get(cid_b, 1.0)
            cx_a, cy_a = (ba[0] + ba[2]) * 0.5, (ba[1] + ba[3]) * 0.5
            cx_b, cy_b = (bb[0] + bb[2]) * 0.5, (bb[1] + bb[3]) * 0.5
            dist = math.hypot(cx_a - cx_b, cy_a - cy_b)
            iou = self._bbox_iou(ba, bb)
            if (iou > 0.18 or dist < near_px) and min(ca, cb) < 0.62:
                return (cid_a.split("_")[0], cid_b.split("_")[0])
        return None

    def process_detections(
        self,
        frame_bgr: np.ndarray,
        results,
        names: dict,
        target_players: dict,
        timestamp: float,
        check_cut: bool = True,
    ) -> dict:
        """
        Match raw YOLO detections to target riders with spatial continuity,
        manual ID swaps, scene-cut reset, axis-separated OneEuroFilter, and diagnostics.
        """
        scene_cut = self._detect_scene_cut(frame_bgr) if check_cut else False
        if scene_cut:
            self.reset(clear_swaps=False)

        h, w = frame_bgr.shape[:2]
        max_jump_px = max(220.0, w * 0.24)

        candidates = {}  # {mapped_label: [(conf, xyxy), ...]}
        debug_boxes = []

        for r in results:
            boxes = r.boxes
            if boxes is None or len(boxes) == 0:
                continue
            xyxy_arr = boxes.xyxy.cpu().numpy()
            cls_arr = boxes.cls.cpu().numpy().astype(int)
            conf_arr = boxes.conf.cpu().numpy()
            for xyxy, cls_id, conf in zip(xyxy_arr, cls_arr, conf_arr):
                raw_label = names[int(cls_id)]
                mapped_label = self.swap_map.get(raw_label, raw_label)
                c = float(conf)
                debug_boxes.append((mapped_label, c, xyxy))
                if mapped_label in target_players:
                    candidates.setdefault(mapped_label, []).append((c, xyxy))

        # Spatial continuity selection per unique rider class
        raw_bboxes = {}
        raw_confs = {}
        for p_id, cand_list in candidates.items():
            prev = self.history_bboxes.get(p_id)
            vel = self.velocities.get(p_id)
            if prev is not None and not scene_cut:
                pred = prev + (vel * 0.5 if vel is not None else 0.0)
                pred_cx = float(pred[0] + pred[2]) * 0.5
                pred_cy = float(pred[1] + pred[3]) * 0.5
                best_score = -1e9
                best_item = None
                for conf, xyxy in cand_list:
                    cx = float(xyxy[0] + xyxy[2]) * 0.5
                    cy = float(xyxy[1] + xyxy[3]) * 0.5
                    dist = math.hypot(cx - pred_cx, cy - pred_cy)
                    # Mild penalty for distant boxes; high-conf detections still recover cleanly
                    dist_pen = min(0.45, (dist / max_jump_px) * 0.35)
                    score = conf - dist_pen
                    if score > best_score:
                        best_score = score
                        best_item = (conf, xyxy)
                if best_item is not None:
                    raw_confs[p_id], raw_bboxes[p_id] = best_item
            else:
                best_item = max(cand_list, key=lambda x: x[0])
                raw_confs[p_id], raw_bboxes[p_id] = best_item

        filtered_bboxes = {}
        opacities = {}
        rider_status = {}  # {p_id: {"state": "locked"|"extrap"|"lost", "conf": float}}
        cur_cutoff = self.base_min_cutoff * self.smoothing_scale

        for p_id in target_players.keys():
            if p_id in raw_bboxes:
                bbox = raw_bboxes[p_id]
                if p_id in self.history_bboxes:
                    raw_vel = np.clip(bbox - self.history_bboxes[p_id], -45.0, 45.0)
                    prev_vel = self.velocities.get(p_id, np.zeros_like(bbox))
                    self.velocities[p_id] = 0.35 * raw_vel + 0.65 * prev_vel
                else:
                    self.velocities[p_id] = np.zeros_like(bbox)
                self.history_bboxes[p_id] = bbox
                self.missing_frames[p_id] = 0
                if p_id not in self.filters:
                    self.filters[p_id] = OneEuroFilter(cur_cutoff, self.base_beta)
                filtered_bboxes[p_id] = self.filters[p_id].process(bbox, timestamp)
                opacities[p_id] = 1.0
                rider_status[p_id] = {"state": "locked", "conf": raw_confs[p_id]}
            elif p_id in self.missing_frames and self.missing_frames[p_id] < self.MAX_FADE_FRAMES:
                self.missing_frames[p_id] += 1
                missed = self.missing_frames[p_id]
                if missed <= self.MAX_EXTRAPOLATE_FRAMES:
                    decay = 0.55 ** missed
                    extrapolated = self.history_bboxes[p_id] + self.velocities[p_id] * decay
                    self.history_bboxes[p_id] = extrapolated
                    filtered_bboxes[p_id] = self.filters[p_id].process(extrapolated, timestamp)
                else:
                    filtered_bboxes[p_id] = self.history_bboxes[p_id]
                opacities[p_id] = max(0.0, 1.0 - (missed / (self.MAX_FADE_FRAMES + 1)))
                rider_status[p_id] = {"state": "extrap", "conf": 0.0}
                if missed >= self.MAX_FADE_FRAMES:
                    self.filters.pop(p_id, None)
                    self.history_bboxes.pop(p_id, None)
                    self.velocities.pop(p_id, None)
                    self._ema_speed.pop(p_id, None)
            else:
                rider_status[p_id] = {"state": "lost", "conf": 0.0}

        telemetry = self._calculate_spurt(filtered_bboxes) if filtered_bboxes else {}
        confused_pair = self._detect_confusion_pair(raw_bboxes, raw_confs, w)

        return {
            "bboxes": filtered_bboxes,
            "opacities": opacities,
            "telemetry": telemetry,
            "rider_status": rider_status,
            "debug_boxes": debug_boxes,
            "confused_pair": confused_pair,
            "scene_cut": scene_cut,
        }


class CaptureGrabber:
    """
    Dedicated low-latency producer thread for live capture cards.
    Always retains only the newest frame (zero buffer lag) and automatically
    reconnects on HDMI signal switch / momentary blackout.
    """

    def __init__(self, device_index: int):
        self.device_index = int(device_index)
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._running = False
        self._thread = None
        self._latest_frame = None
        self._frame_seq = 0
        self.width = 1920
        self.height = 1080
        self.fps = 30.0
        self.connected = False
        self.status_text = "캡처 장치 연결 중..."

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="CaptureGrabber", daemon=True)
        self._thread.start()

    def _open_cap(self):
        backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_DSHOW
        cap = cv2.VideoCapture(self.device_index, backend)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(self.device_index)
        if not cap.isOpened():
            cap.release()
            return None
        # Request 1080p60 MJPG low-latency capture (prevents Windows YUY2 5-15fps cap)
        try:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        except Exception:
            pass
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        cap.set(cv2.CAP_PROP_FPS, 60)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if w > 0 and h > 0:
            self.width, self.height = w, h
        if fps and 1.0 < fps <= 120.0:
            self.fps = float(fps)
        return cap

    def _loop(self):
        cap = None
        fail_streak = 0
        while self._running:
            if cap is None:
                self.connected = False
                self.status_text = f"캡처 #{self.device_index} 연결 시도 중..."
                cap = self._open_cap()
                if cap is None:
                    time.sleep(0.8)
                    continue
                self.connected = True
                self.status_text = f"캡처 #{self.device_index} 연결됨 ({self.width}x{self.height})"
                fail_streak = 0

            ret, frame = cap.read()
            if not ret or frame is None:
                fail_streak += 1
                if fail_streak >= 25:
                    self.connected = False
                    self.status_text = f"신호 끊김 · 캡처 #{self.device_index} 자동 재연결 중..."
                    cap.release()
                    cap = None
                    time.sleep(0.5)
                else:
                    time.sleep(0.02)
                continue

            fail_streak = 0
            with self._lock:
                self._latest_frame = frame
                self._frame_seq += 1
            self._event.set()

        if cap is not None:
            cap.release()

    def read_latest(self, last_seq: int, timeout: float = 0.25):
        self._event.wait(timeout=timeout)
        with self._lock:
            self._event.clear()
            if self._frame_seq == last_seq or self._latest_frame is None:
                return None, last_seq
            return self._latest_frame, self._frame_seq

    def stop(self):
        self._running = False
        self._event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)


class VideoExportWorker(QThread):
    """
    Thread-safe background video writer.
    Receives frames already rendered on the main GUI thread so QFont/QPainter
    is never invoked off the main thread.
    """

    def __init__(self, out_path: str, fps: float, width: int, height: int):
        super().__init__()
        self.out_path = out_path
        self.fps = fps if fps and fps > 1.0 else 30.0
        self.width = width
        self.height = height
        self._queue = queue.Queue(maxsize=120)
        self._running = True
        self.written_frames = 0
        self.failed_open = False

    def enqueue(self, frame_bgr: np.ndarray):
        if not self._running or self.failed_open:
            return
        try:
            self._queue.put_nowait(frame_bgr)
        except queue.Full:
            try:
                self._queue.get_nowait()
                self._queue.put_nowait(frame_bgr)
            except queue.Empty:
                pass

    def run(self):
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(self.out_path, fourcc, self.fps, (self.width, self.height))
        if not writer.isOpened():
            self.failed_open = True
            print(f"[VideoExportWorker] Failed to open VideoWriter: {self.out_path}")
            return
        try:
            while self._running or not self._queue.empty():
                try:
                    frame = self._queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                if frame is None:
                    break
                if frame.shape[1] != self.width or frame.shape[0] != self.height:
                    frame = cv2.resize(frame, (self.width, self.height))
                writer.write(frame)
                self.written_frames += 1
        finally:
            writer.release()

    def stop(self):
        self._running = False
        # Clear pending frames if needed so sentinel always lands without hanging shutdown
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            try:
                self._queue.get_nowait()
                self._queue.put_nowait(None)
            except Exception:
                pass
        self.wait(3000)


class TrackingThread(QThread):
    # Lightweight backpressure signal: UI reads latest packet via take_latest_packet()
    frame_ready = pyqtSignal()
    # total_frames, fps, width, height
    video_meta_ready = pyqtSignal(int, float, int, int)
    progress_updated = pyqtSignal(int, int)
    status_changed = pyqtSignal(str)
    device_ready = pyqtSignal(str)

    def __init__(self, config):
        super().__init__()
        self.config = dict(config)
        self.running = True
        self._lock = threading.Lock()
        self._packet_lock = threading.Lock()
        self._latest_packet = None
        self._pending_ui_signal = False

        self.model_path = str(BASE_DIR / config.get("model_path", "keirin_model_v13.pt"))
        self.device, self.use_half = select_inference_device(config.get("device", "auto"))
        self.model = None

        self.core = KeirinTrackerCore(
            conf_thresh=float(config.get("conf_thresh", 0.22)),
            smoothing_scale=float(config.get("smoothing_scale", 1.0)),
        )

        # Playback controls (file mode)
        self._paused = False
        self._playback_speed = 1.0
        self._seek_target = None
        self._reset_requested = False

        # Engineering diagnostics (polled by UI at 3Hz)
        self._diag_lock = threading.Lock()
        self._diag = {
            "fps": 0.0,
            "infer_ms": 0.0,
            "dropped_frames": 0,
            "device": f"{self.device.upper()}{' FP16' if self.use_half else ''}",
            "rider_status": {},
            "confused_pair": None,
            "active_swaps": [],
            "source_status": "모델 로딩 중...",
        }

    # --- Thread-safe operator controls ---
    def set_paused(self, paused: bool):
        with self._lock:
            self._paused = paused

    def toggle_pause(self) -> bool:
        with self._lock:
            self._paused = not self._paused
            return self._paused

    def set_playback_speed(self, speed: float):
        with self._lock:
            self._playback_speed = max(0.25, min(2.0, float(speed)))

    def request_seek(self, frame_idx: int):
        with self._lock:
            self._seek_target = max(0, int(frame_idx))

    def request_reset(self, clear_swaps: bool = False):
        with self._lock:
            self._reset_requested = True
            if clear_swaps:
                self.core.swap_map.clear()

    def set_conf_threshold(self, conf: float):
        with self._lock:
            self.core.conf_thresh = max(0.05, min(0.85, float(conf)))

    def set_smoothing_scale(self, scale: float):
        with self._lock:
            self.core.set_smoothing_scale(scale)

    def toggle_swap_pair(self, num_a: str, num_b: str):
        with self._lock:
            self.core.toggle_swap_pair(num_a, num_b)
            swaps = self.core.active_swap_pairs()
        with self._diag_lock:
            self._diag["active_swaps"] = swaps

    def clear_swaps(self):
        with self._lock:
            self.core.clear_swaps()
        with self._diag_lock:
            self._diag["active_swaps"] = []

    def update_players(self, players_dict: dict):
        with self._lock:
            self.config['players'] = players_dict

    def _get_target_players_snapshot(self):
        with self._lock:
            return dict(self.config.get('players', {}))

    def take_latest_packet(self):
        """Consume latest frame packet (backpressure: supersedes unread older frames)."""
        with self._packet_lock:
            pkt = self._latest_packet
            self._latest_packet = None
            self._pending_ui_signal = False
            return pkt

    def _publish_packet(self, packet: dict):
        should_emit = False
        with self._packet_lock:
            if self._latest_packet is not None:
                with self._diag_lock:
                    self._diag["dropped_frames"] += 1
            self._latest_packet = packet
            if not self._pending_ui_signal:
                self._pending_ui_signal = True
                should_emit = True
        if should_emit:
            self.frame_ready.emit()

    def get_diagnostics(self) -> dict:
        with self._diag_lock:
            return dict(self._diag)

    def _load_model_async(self) -> bool:
        self.status_changed.emit(f"AI 모델 로딩 중 ({self.device.upper()})...")
        if not os.path.exists(self.model_path):
            msg = f"모델 파일을 찾을 수 없습니다: {self.model_path}"
            self.status_changed.emit(msg)
            print(f"[TrackingThread] {msg}")
            return False
        self.model = YOLO(self.model_path).to(self.device)
        validate_model_schema(self.model)
        # Dummy warm-up pass so first live broadcast frame doesn't hitch
        try:
            dummy = np.zeros((360, 640, 3), dtype=np.uint8)
            self.model.predict(dummy, conf=0.5, verbose=False, device=self.device, half=self.use_half)
        except Exception:
            if self.use_half:
                self.use_half = False
        dev_label = f"{self.device.upper()}{' FP16' if self.use_half else ''}"
        with self._diag_lock:
            self._diag["device"] = dev_label
            self._diag["source_status"] = "실행 중"
        self.device_ready.emit(dev_label)
        print(f"[TrackingThread] Model ready on {dev_label}")
        return True

    def _run_image_preview(self):
        img_path = self.config['source_path']
        frame = cv2.imread(img_path)
        if frame is None:
            self.status_changed.emit(f"프리뷰 이미지 로드 실패: {img_path}")
            return
        h, w = frame.shape[:2]
        self.video_meta_ready.emit(0, 30.0, w, h)

        t0 = time.perf_counter()
        results = self.model.predict(
            frame,
            conf=self.core.conf_thresh,
            iou=0.63,
            verbose=False,
            device=self.device,
            half=self.use_half,
        )
        infer_ms = (time.perf_counter() - t0) * 1000.0

        while self.running:
            target_players = self._get_target_players_snapshot()
            with self._lock:
                res = self.core.process_detections(
                    frame, results, self.model.names, target_players, time.perf_counter(), check_cut=False
                )
            with self._diag_lock:
                self._diag["fps"] = 10.0
                self._diag["infer_ms"] = infer_ms
                self._diag["rider_status"] = res["rider_status"]
                self._diag["confused_pair"] = res["confused_pair"]
                self._diag["active_swaps"] = self.core.active_swap_pairs()
                self._diag["source_status"] = "샘플 프리뷰"
            self._publish_packet({
                "frame": frame.copy(),
                "bboxes": res["bboxes"],
                "opacities": res["opacities"],
                "telemetry": res["telemetry"],
                "debug_boxes": res["debug_boxes"],
                "confused_pair": res["confused_pair"],
                "scene_cut": False,
            })
            time.sleep(0.15)

    def run(self):
        cap = None
        grabber = None
        try:
            if not self._load_model_async():
                return

            src_type = self.config.get('source_type', 'file')
            if src_type == 'preview':
                self._run_image_preview()
                return

            source = self.config['source_path']
            is_file = (src_type == 'file')
            fps = 30.0
            total_frames = 0

            if src_type == 'capture':
                grabber = CaptureGrabber(int(source))
                grabber.start()
                # Wait briefly for initial resolution metadata
                wait_until = time.perf_counter() + 2.5
                while self.running and not grabber.connected and time.perf_counter() < wait_until:
                    time.sleep(0.05)
                fps = grabber.fps
                self.video_meta_ready.emit(0, float(fps), grabber.width, grabber.height)
                self.status_changed.emit(grabber.status_text)
            else:
                cap = cv2.VideoCapture(source)
                if not cap.isOpened():
                    self.status_changed.emit(f"영상 파일을 열 수 없습니다: {source}")
                    return
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fps = cap.get(cv2.CAP_PROP_FPS)
                if not fps or fps <= 1.0 or fps > 120.0:
                    fps = 30.0
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                self.video_meta_ready.emit(total_frames, float(fps), width, height)
                self.status_changed.emit("파일 재생 중")

            frame_idx = 0
            last_grab_seq = 0
            fps_win_start = time.perf_counter()
            fps_win_count = 0

            while self.running:
                with self._lock:
                    seek_to = self._seek_target
                    self._seek_target = None
                    paused = self._paused
                    speed = self._playback_speed
                    do_reset = self._reset_requested
                    self._reset_requested = False
                    conf_thresh = self.core.conf_thresh

                if do_reset:
                    with self._lock:
                        self.core.reset(clear_swaps=False)

                if is_file and seek_to is not None and cap is not None:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, seek_to)
                    frame_idx = seek_to
                    with self._lock:
                        self.core.reset(clear_swaps=False)

                if is_file and paused:
                    time.sleep(0.05)
                    continue

                loop_start = time.perf_counter()

                if grabber is not None:
                    frame, last_grab_seq = grabber.read_latest(last_grab_seq, timeout=0.2)
                    if frame is None:
                        with self._diag_lock:
                            self._diag["source_status"] = grabber.status_text
                        continue
                else:
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        with self._lock:
                            self._paused = True
                        self.status_changed.emit("영상 재생 완료 (일시정지)")
                        time.sleep(0.05)
                        continue

                frame_idx += 1
                target_players = self._get_target_players_snapshot()

                t_inf = time.perf_counter()
                results = self.model.predict(
                    frame,
                    conf=conf_thresh,
                    iou=0.63,
                    verbose=False,
                    device=self.device,
                    half=self.use_half,
                )
                infer_ms = (time.perf_counter() - t_inf) * 1000.0

                ts = (frame_idx / fps) if is_file else time.perf_counter()
                with self._lock:
                    res = self.core.process_detections(
                        frame, results, self.model.names, target_players, ts, check_cut=True
                    )
                    active_swaps = self.core.active_swap_pairs()

                fps_win_count += 1
                now = time.perf_counter()
                dt_win = now - fps_win_start
                if dt_win >= 0.6:
                    measured_fps = fps_win_count / dt_win
                    fps_win_count = 0
                    fps_win_start = now
                else:
                    measured_fps = None

                with self._diag_lock:
                    if measured_fps is not None:
                        self._diag["fps"] = measured_fps
                    self._diag["infer_ms"] = infer_ms
                    self._diag["rider_status"] = res["rider_status"]
                    self._diag["confused_pair"] = res["confused_pair"]
                    self._diag["active_swaps"] = active_swaps
                    self._diag["source_status"] = grabber.status_text if grabber else "재생 중"

                self._publish_packet({
                    "frame": frame.copy(),
                    "bboxes": res["bboxes"],
                    "opacities": res["opacities"],
                    "telemetry": res["telemetry"],
                    "debug_boxes": res["debug_boxes"],
                    "confused_pair": res["confused_pair"],
                    "scene_cut": res["scene_cut"],
                })

                if is_file and total_frames > 0:
                    self.progress_updated.emit(frame_idx, total_frames)

                if is_file:
                    target_dt = 1.0 / (fps * speed)
                    elapsed = time.perf_counter() - loop_start
                    if elapsed < target_dt:
                        time.sleep(target_dt - elapsed)

        except Exception as e:
            self.status_changed.emit(f"트래킹 오류: {e}")
            print(f"Fatal Thread Error: {e}")
            traceback.print_exc()
        finally:
            if grabber is not None:
                grabber.stop()
            if cap is not None:
                cap.release()
            self.model = None
            if torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass

    def stop(self):
        self.running = False
        self.wait(3000)
