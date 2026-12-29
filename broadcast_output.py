"""
Broadcast Alpha / Key-Fill output helper for KeirinTracker.
Supports:
  1. NDI RGBA (True Alpha Straight RGBA8888 via dedicated async worker thread)
  2. Transparent Alpha Window Mode (for OBS / vMix Window Capture)
"""

import queue
import threading
import time
import numpy as np
from PyQt6.QtGui import QImage

try:
    import NDIlib as ndi
    HAS_NDI = True
except Exception:
    ndi = None
    HAS_NDI = False

_ndi_init_lock = threading.Lock()
_ndi_refcount = 0


def _ndi_acquire() -> bool:
    global _ndi_refcount
    if not HAS_NDI:
        return False
    with _ndi_init_lock:
        if _ndi_refcount == 0:
            if not ndi.initialize():
                return False
        _ndi_refcount += 1
        return True


def _ndi_release():
    global _ndi_refcount
    if not HAS_NDI:
        return
    with _ndi_init_lock:
        if _ndi_refcount > 0:
            _ndi_refcount -= 1
            if _ndi_refcount == 0:
                try:
                    ndi.destroy()
                except Exception:
                    pass


class AlphaStreamSender:
    """
    Non-blocking broadcast alpha stream sender.
    When NDI is available, frames are converted to Straight RGBA8888 and pushed
    from a dedicated background thread (1-slot drop-old queue) so the PyQt6
    GUI thread is never blocked by NDI pacing.
    """

    def __init__(self, stream_name: str = "KeirinTracker Alpha", fps: float = 30.0):
        self.stream_name = stream_name
        self.backend = "window"
        self._ndi_send = None
        self._ndi_acquired = False
        self._lock = threading.Lock()
        self._fps_n, self._fps_d = self._fps_to_rational(fps)

        self._queue = queue.Queue(maxsize=1)
        self._running = False
        self._worker = None

        self.sent_frames = 0
        self.dropped_frames = 0
        self.last_error = ""
        self._fps_window_start = time.perf_counter()
        self._fps_window_frames = 0
        self.ndi_fps = 0.0

        if HAS_NDI:
            try:
                if _ndi_acquire():
                    self._ndi_acquired = True
                    send_create = ndi.SendCreate()
                    send_create.ndi_name = stream_name
                    # Disable NDI clock pacing on the sender to avoid stalling live pipelines
                    if hasattr(send_create, "clock_video"):
                        send_create.clock_video = False
                    self._ndi_send = ndi.send_create(send_create)
                    if self._ndi_send is not None:
                        self.backend = "ndi"
                        self._running = True
                        self._worker = threading.Thread(
                            target=self._worker_loop, name="NDISenderThread", daemon=True
                        )
                        self._worker.start()
                    else:
                        _ndi_release()
                        self._ndi_acquired = False
            except Exception as e:
                self.last_error = str(e)
                self._ndi_send = None
                self.backend = "window"
                if self._ndi_acquired:
                    _ndi_release()
                    self._ndi_acquired = False

    @staticmethod
    def _fps_to_rational(fps: float) -> tuple[int, int]:
        if not fps or fps <= 1.0:
            return (30000, 1001)
        if abs(fps - 59.94) < 0.2:
            return (60000, 1001)
        if abs(fps - 29.97) < 0.2:
            return (30000, 1001)
        if abs(fps - 23.976) < 0.2:
            return (24000, 1001)
        return (int(round(fps * 1000)), 1000)

    def set_fps(self, fps: float):
        with self._lock:
            self._fps_n, self._fps_d = self._fps_to_rational(fps)

    def status_label(self) -> str:
        if self.backend == "ndi":
            return f"NDI Straight RGBA ({self.stream_name})"
        return "투명 알파 창 모드 (OBS / vMix 창 캡처)"

    def send_qimage(self, qimage: QImage):
        """Enqueue a QImage for asynchronous Straight RGBA8888 NDI transmission."""
        if self.backend != "ndi" or not self._running or qimage is None or qimage.isNull():
            return
        # Deep-copy lightweight handle so QImage buffer stays valid on worker thread
        frame_copy = qimage.copy()
        try:
            self._queue.put_nowait(frame_copy)
        except queue.Full:
            try:
                self._queue.get_nowait()
                self.dropped_frames += 1
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(frame_copy)
            except queue.Full:
                self.dropped_frames += 1

    def _worker_loop(self):
        while self._running:
            try:
                qimg = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if qimg is None:
                break
            try:
                # NDI FOURCC_VIDEO_TYPE_RGBA expects Straight (unpremultiplied) Alpha
                if qimg.format() != QImage.Format.Format_RGBA8888:
                    rgba = qimg.convertToFormat(QImage.Format.Format_RGBA8888)
                else:
                    rgba = qimg

                w, h = rgba.width(), rgba.height()
                stride = rgba.bytesPerLine()
                ptr = rgba.constBits()
                ptr.setsize(h * stride)
                raw = np.frombuffer(ptr, dtype=np.uint8).reshape((h, stride))
                if stride == w * 4:
                    arr = np.ascontiguousarray(raw.reshape((h, w, 4)))
                else:
                    arr = np.ascontiguousarray(raw[:, : w * 4].reshape((h, w, 4)))

                with self._lock:
                    fps_n, fps_d = self._fps_n, self._fps_d

                video_frame = ndi.VideoFrameV2()
                video_frame.data = arr
                video_frame.FourCC = ndi.FOURCC_VIDEO_TYPE_RGBA
                if hasattr(video_frame, "xres"):
                    video_frame.xres = w
                if hasattr(video_frame, "yres"):
                    video_frame.yres = h
                if hasattr(video_frame, "line_stride_in_bytes"):
                    video_frame.line_stride_in_bytes = w * 4
                video_frame.frame_rate_N = fps_n
                video_frame.frame_rate_D = fps_d
                ndi.send_send_video_v2(self._ndi_send, video_frame)

                self.sent_frames += 1
                self._fps_window_frames += 1
                now = time.perf_counter()
                dt = now - self._fps_window_start
                if dt >= 1.0:
                    self.ndi_fps = self._fps_window_frames / dt
                    self._fps_window_frames = 0
                    self._fps_window_start = now
            except Exception as e:
                self.last_error = str(e)

    def close(self):
        self._running = False
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            try:
                self._queue.get_nowait()
                self._queue.put_nowait(None)
            except Exception:
                pass
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=1.5)
        self._worker = None

        if self._ndi_send is not None and HAS_NDI:
            try:
                ndi.send_destroy(self._ndi_send)
            except Exception:
                pass
            self._ndi_send = None
        if self._ndi_acquired:
            _ndi_release()
            self._ndi_acquired = False
