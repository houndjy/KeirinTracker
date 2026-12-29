import json
import math
from pathlib import Path
import sys
import cv2
import numpy as np

from PyQt6.QtCore import Qt, QRectF, QPointF
from PyQt6.QtGui import (
    QColor, QFont, QFontMetrics, QImage, QPainter, QPainterPath, QPen,
    QPolygonF, QRadialGradient
)

BASE_DIR = Path(__file__).resolve().parent

# Korean broadcast sans + Roboto tabular numerals (Al Jazeera DESIGN.md adaptation)
DEFAULT_FONT = "Malgun Gothic" if sys.platform == "win32" else "Apple SD Gothic Neo"
LATIN_FONT = "Roboto" if sys.platform != "win32" else "Segoe UI"

# Load exported Al Jazeera DTCG tokens with safe defaults
def _load_design_colors() -> dict:
    defaults = {
        "primary": "#fa9000",       # Al Jazeera broadcast orange
        "on-primary": "#ffffff",
        "live-red": "#c31833",      # Al Jazeera live / spurt red
        "ink": "#000000",           # Pure black high-contrast ink
        "charcoal": "#333333",
        "slate": "#595959",
        "canvas": "#ffffff",        # 100% opaque white card
        "soft": "#f0f0f0",          # Neutral chip fill
        "hairline": "#d8d8d8",
    }
    tokens_path = BASE_DIR / "design-tokens.json"
    if tokens_path.exists():
        try:
            raw = json.loads(tokens_path.read_text(encoding="utf-8"))
            color_map = raw.get("color", {})
            for key in list(defaults.keys()):
                val = color_map.get(key, {}).get("$value")
                if isinstance(val, str) and val.startswith("#"):
                    defaults[key] = val
        except Exception:
            pass
    return defaults


_TOKENS = _load_design_colors()

AJ_PRIMARY = QColor(_TOKENS["primary"])
AJ_ON_PRIMARY = QColor(_TOKENS["on-primary"])
AJ_LIVE_RED = QColor(_TOKENS["live-red"])
AJ_INK = QColor(_TOKENS["ink"])
AJ_CHARCOAL = QColor(_TOKENS["charcoal"])
AJ_SLATE = QColor(_TOKENS["slate"])
AJ_CANVAS = QColor(_TOKENS["canvas"])
AJ_SOFT = QColor(_TOKENS["soft"])
AJ_HAIRLINE = QColor(_TOKENS["hairline"])

# Official Keirin uniform colors (1-7) tuned for WCAG AAA contrast on TV broadcast
KEIRIN_COLORS = {
    '1': (255, 255, 255),  # White   -> black text + black divider
    '2': (17, 17, 17),     # Black   -> white text + white inner rim
    '3': (220, 38, 38),    # Deep Crimson Red -> white text
    '4': (37, 99, 235),    # Royal Blue       -> white text
    '5': (250, 204, 21),   # Bright Yellow    -> black text (12.8:1 AAA)
    '6': (22, 163, 74),    # Vivid Green      -> white text
    '7': (244, 114, 182),  # Light Pink       -> black text (distinct from #3 red)
}


def _bib_text_color(rank_num: str, rgb: tuple) -> QColor:
    if rank_num in ('1', '5', '7'):
        return AJ_INK
    if rank_num in ('2', '3', '4', '6'):
        return AJ_ON_PRIMARY
    lum = (rgb[0] * 299 + rgb[1] * 587 + rgb[2] * 114) / 1000.0
    return AJ_INK if lum > 145 else AJ_ON_PRIMARY


def _is_bright(rgb) -> bool:
    return (rgb[0] * 299 + rgb[1] * 587 + rgb[2] * 114) / 1000.0 > 145


class Renderer:
    """
    Senior-friendly On-Air Broadcast Renderer based on Al Jazeera DESIGN.md:
    - 100% opaque white (#ffffff) cards with thick black (#000000) outlines
    - Single 1920x1080 logical layout calculation per frame (zero multi-window jitter)
    - Resolution-normalized typography (1080p reference) for WYSIWYG Preview & Broadcast
    - 2-Pass rendering: all leader lines strictly beneath all rider tags
    - Zero rank calculation or timing tower dependency
    """

    LOGICAL_W = 1920.0
    LOGICAL_H = 1080.0

    def __init__(self, config):
        self.config = config
        # Per-rider smoothed tag positions, vertical anchor baseline, slot hysteresis & skyline rail
        # ALL stored strictly in 1920x1080 logical video coordinates (immune to multi-window resize!)
        self._smooth_tag_pos = {}
        self._smooth_anchor_y = {}
        self._tag_slot_tier = {}   # {p_id: (tier_int, hold_frames)}
        self._smooth_rail_y = None
        self._cached_logical_rects = {}
        self._layout_valid = False
        self._font_cache = {}

    def invalidate_layout_cache(self):
        """Force logical layout refresh on next paint (e.g., preset/skyline/focus toggle)."""
        self._layout_valid = False

    def reset_smoothing(self):
        """Clear temporal smoothing state (e.g., race switch or seek)."""
        self._smooth_tag_pos.clear()
        self._smooth_anchor_y.clear()
        self._tag_slot_tier.clear()
        self._smooth_rail_y = None
        self._cached_logical_rects.clear()
        self._layout_valid = False

    def update_layout(
        self,
        src_w: int,
        src_h: int,
        bboxes: dict,
        ui_state: dict = None,
        telemetry: dict = None,
        advance_time: bool = True,
    ):
        """
        Compute anti-overlap tag layout & temporal smoothing ONCE per video frame
        in canonical 1920x1080 logical coordinates. All render targets (Preview,
        Program Output, NDI, Export) reuse these exact coordinates without mutating state.
        """
        if not bboxes or not src_w or not src_h:
            self._cached_logical_rects = {}
            self._layout_valid = True
            if not bboxes:
                self._smooth_tag_pos.clear()
                self._smooth_anchor_y.clear()
                self._tag_slot_tier.clear()
            return

        ui_state = ui_state or {}
        variant = ui_state.get("design_variant", self.config.get("design_variant", "A"))
        show_telemetry = ui_state.get("show_telemetry", True)
        skyline_rail = ui_state.get("skyline_rail", False)
        focused_num = ui_state.get("focused_num", None)
        stabilize_strong = ui_state.get("stabilize_strong", True)
        muted_nums = set(ui_state.get("muted_nums") or ())

        active_bboxes = {
            p_id: b for p_id, b in bboxes.items()
            if p_id.split("_")[0] not in muted_nums
        }
        if not active_bboxes:
            self._cached_logical_rects = {}
            self._layout_valid = True
            return

        sx = self.LOGICAL_W / float(src_w)
        sy = self.LOGICAL_H / float(src_h)
        logical_bboxes = {
            p_id: (b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy)
            for p_id, b in active_bboxes.items()
        }
        logical_rect = QRectF(0.0, 0.0, self.LOGICAL_W, self.LOGICAL_H)
        fonts = self._get_fonts(1.0)
        self._cached_logical_rects = self._compute_tag_layout(
            logical_bboxes,
            logical_rect,
            variant,
            fonts,
            1.0,
            focused_num=focused_num,
            skyline_rail=skyline_rail,
            telemetry=telemetry if show_telemetry else None,
            stabilize_strong=stabilize_strong,
            advance_time=advance_time,
        )
        self._layout_valid = True

    def _get_fonts(self, scale: float) -> dict:
        key = round(scale, 2)
        cached = self._font_cache.get(key)
        if cached is not None:
            return cached

        def _px_font(family: str, base_px: float, weight: QFont.Weight) -> QFont:
            f = QFont(family)
            f.setPixelSize(max(10, int(round(base_px * scale))))
            f.setWeight(weight)
            return f

        fonts = {
            "bib": _px_font(DEFAULT_FONT, 30.0, QFont.Weight.Black),
            "name": _px_font(DEFAULT_FONT, 27.0, QFont.Weight.ExtraBold),
            "chip": _px_font(DEFAULT_FONT, 18.0, QFont.Weight.Bold),
            "spurt": _px_font(DEFAULT_FONT, 18.0, QFont.Weight.Black),
            "focus_num": _px_font(DEFAULT_FONT, 42.0, QFont.Weight.Black),
            "focus_name": _px_font(DEFAULT_FONT, 34.0, QFont.Weight.ExtraBold),
            "focus_meta": _px_font(DEFAULT_FONT, 20.0, QFont.Weight.Bold),
        }
        if len(self._font_cache) > 16:
            self._font_cache.clear()
        self._font_cache[key] = fonts
        return fonts

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def draw_on_painter(
        self,
        painter: QPainter,
        canvas_w: int,
        canvas_h: int,
        scale_x: float,
        scale_y: float,
        x_offset: int,
        y_offset: int,
        bboxes: dict,
        opacities: dict = None,
        ui_state: dict = None,
        telemetry: dict = None,
        video_w: int = None,
        video_h: int = None,
        is_preview: bool = False,
        debug_boxes: list = None,
        confused_pair: tuple = None,
    ):
        ui_state = ui_state or {}
        show_overlays = ui_state.get("show_overlays", True)

        opacities = opacities or {p_id: 1.0 for p_id in bboxes}
        telemetry = telemetry or {}
        variant = ui_state.get("design_variant", self.config.get("design_variant", "A"))
        show_team_lines = ui_state.get("show_team_lines", True)
        show_telemetry = ui_state.get("show_telemetry", True)
        skyline_rail = ui_state.get("skyline_rail", False)
        focused_num = ui_state.get("focused_num", None)  # '1'..'7' or None
        muted_nums = set(ui_state.get("muted_nums") or ())

        vw = float(video_w) if (video_w and video_w > 0) else float(canvas_w)
        vh = float(video_h) if (video_h and video_h > 0) else float(canvas_h)
        video_rect = QRectF(float(x_offset), float(y_offset), vw, vh)

        # Normalize all visual sizes to 1080p broadcast reference
        scale = max(0.45, min(2.0, vh / 1080.0))
        fonts = self._get_fonts(scale)

        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        # Filter out muted riders cleanly
        active_bboxes = {
            p_id: b for p_id, b in (bboxes or {}).items()
            if p_id.split("_")[0] not in muted_nums
        }

        if show_overlays and active_bboxes:
            transformed = {}
            for p_id, bbox in active_bboxes.items():
                x1, y1, x2, y2 = bbox
                transformed[p_id] = (
                    x1 * scale_x + x_offset,
                    y1 * scale_y + y_offset,
                    x2 * scale_x + x_offset,
                    y2 * scale_y + y_offset,
                )

            if variant == "G":
                self._draw_ground_rings(painter, transformed, opacities, focused_num, scale)

            # Reuse frame-once 1920x1080 logical layout when available (zero multi-window jitter!)
            if self._layout_valid and set(self._cached_logical_rects.keys()) == set(transformed.keys()):
                sx_map = vw / self.LOGICAL_W
                sy_map = vh / self.LOGICAL_H
                tag_rects = {
                    p_id: QRectF(
                        x_offset + lr.left() * sx_map,
                        y_offset + lr.top() * sy_map,
                        lr.width() * sx_map,
                        lr.height() * sy_map,
                    )
                    for p_id, lr in self._cached_logical_rects.items()
                }
            else:
                src_w = int(round(vw / scale_x)) if scale_x > 1e-6 else int(vw)
                src_h = int(round(vh / scale_y)) if scale_y > 1e-6 else int(vh)
                self.update_layout(src_w, src_h, active_bboxes, ui_state=ui_state, telemetry=telemetry, advance_time=True)
                sx_map = vw / self.LOGICAL_W
                sy_map = vh / self.LOGICAL_H
                tag_rects = {
                    p_id: QRectF(
                        x_offset + lr.left() * sx_map,
                        y_offset + lr.top() * sy_map,
                        lr.width() * sx_map,
                        lr.height() * sy_map,
                    )
                    for p_id, lr in self._cached_logical_rects.items()
                }

            # Team / training-ground alliance arcs underneath leader lines and tags
            if show_team_lines:
                self._draw_team_energy_lines(painter, transformed, opacities, focused_num, scale)

            sorted_ids = sorted(transformed.keys(), key=lambda pid: transformed[pid][1])

            # PASS 1: Draw ALL leader lines & helmet anchors strictly underneath ALL tags
            for p_id in sorted_ids:
                alpha = float(opacities.get(p_id, 1.0))
                if alpha <= 0.02:
                    continue
                bib_num = p_id.split("_")[0]
                if focused_num and focused_num != bib_num:
                    alpha *= 0.35
                self._draw_leader_line(
                    painter=painter,
                    p_id=p_id,
                    bbox=transformed[p_id],
                    tag_rect=tag_rects[p_id],
                    alpha=alpha,
                    scale=scale,
                    t_info=telemetry.get(p_id) if show_telemetry else None,
                )

            # PASS 2: Draw ALL opaque high-contrast rider tags on top
            for p_id in sorted_ids:
                alpha = float(opacities.get(p_id, 1.0))
                if alpha <= 0.02:
                    continue
                bib_num = p_id.split("_")[0]
                if focused_num and focused_num != bib_num:
                    alpha *= 0.35
                self._draw_player_tag(
                    painter=painter,
                    p_id=p_id,
                    tag_rect=tag_rects[p_id],
                    variant=variant,
                    alpha=alpha,
                    is_focused=(focused_num == bib_num),
                    fonts=fonts,
                    scale=scale,
                    t_info=telemetry.get(p_id) if show_telemetry else None,
                )

            # Preview-ONLY confusion pair indicator (NEVER drawn on Program Output / NDI / Export)
            if is_preview and confused_pair:
                pair_set = set(confused_pair)
                badge_txt = f"{confused_pair[0]}↔{confused_pair[1]}?"
                for p_id in sorted_ids:
                    if p_id.split("_")[0] in pair_set and p_id in tag_rects:
                        self._draw_preview_confusion_ring(painter, tag_rects[p_id], badge_txt, fonts["chip"], scale)

        # Off-track HUD: Al Jazeera Broadcast Focus Card (bottom-center, Title Safe 5%)
        if show_overlays and focused_num and focused_num not in muted_nums:
            self._draw_focus_card(
                painter, video_rect, focused_num, fonts, scale,
                telemetry=telemetry if show_telemetry else None,
            )

        # Preview-ONLY diagnostic overlays (Debug BBoxes + Title Safe 90% guides)
        if is_preview:
            if ui_state.get("show_debug_bbox", False) and debug_boxes:
                self._draw_preview_debug_boxes(painter, debug_boxes, scale_x, scale_y, x_offset, y_offset, fonts["chip"], scale)
            if ui_state.get("show_safe_guides", False):
                self._draw_preview_safe_guides(painter, video_rect, fonts["chip"], scale)

        painter.restore()

    def render_to_cv_frame(
        self,
        frame_bgr: np.ndarray,
        bboxes: dict,
        opacities: dict = None,
        ui_state: dict = None,
        telemetry: dict = None,
    ) -> np.ndarray:
        """Render the exact same broadcast overlay directly onto a BGR OpenCV frame."""
        h, w, _ = frame_bgr.shape
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        qimg = QImage(rgb.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()

        painter = QPainter(qimg)
        self.draw_on_painter(
            painter=painter,
            canvas_w=w,
            canvas_h=h,
            scale_x=1.0,
            scale_y=1.0,
            x_offset=0,
            y_offset=0,
            bboxes=bboxes,
            opacities=opacities,
            ui_state=ui_state,
            telemetry=telemetry,
            video_w=w,
            video_h=h,
        )
        painter.end()

        ptr = qimg.bits()
        ptr.setsize(h * w * 3)
        out_rgb = np.frombuffer(ptr, dtype=np.uint8).reshape((h, w, 3))
        return cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)

    def render_rgba_overlay(
        self,
        width: int,
        height: int,
        bboxes: dict,
        opacities: dict = None,
        ui_state: dict = None,
        telemetry: dict = None,
    ) -> QImage:
        """Render overlays onto a transparent RGBA canvas for NDI / Alpha streaming."""
        # Render internally in premultiplied RGBA for clean Qt antialiasing, then return Straight RGBA8888
        qimg = QImage(width, height, QImage.Format.Format_RGBA8888_Premultiplied)
        qimg.fill(Qt.GlobalColor.transparent)
        painter = QPainter(qimg)
        self.draw_on_painter(
            painter=painter,
            canvas_w=width,
            canvas_h=height,
            scale_x=1.0,
            scale_y=1.0,
            x_offset=0,
            y_offset=0,
            bboxes=bboxes,
            opacities=opacities,
            ui_state=ui_state,
            telemetry=telemetry,
            video_w=width,
            video_h=height,
        )
        painter.end()
        return qimg.convertToFormat(QImage.Format.Format_RGBA8888)

    # ------------------------------------------------------------------
    # Anti-Overlap Layout (Rank-Free + Heavy Vertical Stabilization in 1920x1080)
    # ------------------------------------------------------------------
    def _compute_tag_layout(
        self,
        transformed,
        video_rect: QRectF,
        variant: str,
        fonts: dict,
        scale: float,
        focused_num=None,
        skyline_rail=False,
        telemetry=None,
        stabilize_strong: bool = True,
        advance_time: bool = True,
    ):
        players_cfg = self.config.get("players", {})
        team_data = self.config.get("player_team_data", {})
        telemetry = telemetry or {}
        fm_name = QFontMetrics(fonts["name"])
        fm_chip = QFontMetrics(fonts["chip"])
        fm_spurt = QFontMetrics(fonts["spurt"])

        tag_h = (58.0 if variant == "B" else 54.0) * scale
        margin_x = max(12.0, video_rect.width() * 0.035)
        margin_y = max(12.0, video_rect.height() * 0.035)
        gap_y = 10.0 * scale
        tier_step = tag_h + gap_y

        min_x = video_rect.left() + margin_x
        max_x_bound = video_rect.right() - margin_x
        min_y = video_rect.top() + margin_y
        max_y_bound = video_rect.bottom() - margin_y

        # Stabilization tuning (Strong = broadcast rail-like stability; Standard = balanced)
        hold_required = 48 if stabilize_strong else 22
        drop_clear_x = 38.0 if stabilize_strong else 24.0
        anchor_dead_y = (22.0 if stabilize_strong else 10.0) * scale
        anchor_alpha_y = 0.04 if stabilize_strong else 0.10
        rail_dead_y = (28.0 if stabilize_strong else 14.0) * scale
        rail_alpha_y = 0.025 if stabilize_strong else 0.06
        dead_x = (4.5 if stabilize_strong else 2.5) * scale
        alpha_x = 0.18 if stabilize_strong else 0.26
        dead_y = (22.0 if stabilize_strong else 10.0) * scale
        alpha_y = 0.045 if stabilize_strong else 0.10
        tier_alpha_y = 0.085 if stabilize_strong else 0.15

        rail_base_y = None
        if skyline_rail and transformed:
            peloton_top = min(b[1] for b in transformed.values())
            raw_rail_y = max(min_y + tier_step, min(max_y_bound - tag_h, peloton_top - tag_h - 36.0 * scale))
            if self._smooth_rail_y is None or abs(raw_rail_y - self._smooth_rail_y) > 260.0 * scale:
                self._smooth_rail_y = raw_rail_y
            elif advance_time and abs(raw_rail_y - self._smooth_rail_y) >= rail_dead_y:
                self._smooth_rail_y += (raw_rail_y - self._smooth_rail_y) * rail_alpha_y
            rail_base_y = self._smooth_rail_y
        else:
            self._smooth_rail_y = None

        # Rank-free deterministic priority: Focused spotlight rider first, then bib number 1->7
        def _priority_key(pid):
            num_str = pid.split("_")[0]
            num_int = int(num_str) if num_str.isdigit() else 99
            is_not_focused = 0 if (focused_num and num_str == focused_num) else 1
            return (is_not_focused, num_int)

        ordered = sorted(transformed.keys(), key=_priority_key)
        placed_rects = []
        target_rects = {}
        tier_changed_ids = set()

        def _collides(cand: QRectF, pad_x: float = 8.0) -> bool:
            px = pad_x * scale
            for other in placed_rects:
                if cand.intersects(other.adjusted(-px, -gap_y * 0.85, px, gap_y * 0.85)):
                    return True
            return False

        for p_id in ordered:
            x1, y1, x2, y2 = transformed[p_id]
            cx = (x1 + x2) * 0.5
            bib_num = p_id.split("_")[0]
            p_info = players_cfg.get(p_id, {})
            t_info = team_data.get(p_id, {})
            tel = telemetry.get(p_id)
            is_spurt = bool(tel and tel.get("spurt"))
            name = (p_info.get("text1") or "").strip()
            is_shared = bool(t_info.get("is_shared", False))
            abbr = (t_info.get("team_abbr") or "").strip()[:3]

            spurt_w = (fm_spurt.horizontalAdvance("▲") + 10.0 * scale) if is_spurt else 0.0
            label = name if name else f"{bib_num}번"

            if variant == "B":
                shape_w = 42.0 * scale
                bib_w = 38.0 * scale
                name_w = fm_name.horizontalAdvance(label)
                tag_w = max(160.0 * scale, shape_w + bib_w + name_w + spurt_w + 34.0 * scale)
            else:
                bib_w = 44.0 * scale
                name_w = fm_name.horizontalAdvance(label)
                chip_w = (fm_chip.horizontalAdvance(abbr) + 22.0 * scale) if (is_shared and abbr) else 0.0
                tag_w = max(136.0 * scale, bib_w + name_w + chip_w + spurt_w + 30.0 * scale)

            tx = max(min_x, min(max_x_bound - tag_w, cx - tag_w * 0.5))

            # Heavily damped per-rider vertical baseline (absorbs pedaling & YOLO y1 bounce)
            raw_base_y = max(min_y, min(max_y_bound - tag_h, y1 - tag_h - 26.0 * scale))
            if p_id not in self._smooth_anchor_y or abs(raw_base_y - self._smooth_anchor_y[p_id]) > 240.0 * scale:
                self._smooth_anchor_y[p_id] = raw_base_y
            elif advance_time and abs(raw_base_y - self._smooth_anchor_y[p_id]) >= anchor_dead_y:
                self._smooth_anchor_y[p_id] += (raw_base_y - self._smooth_anchor_y[p_id]) * anchor_alpha_y

            base_y = rail_base_y if rail_base_y is not None else self._smooth_anchor_y[p_id]

            prev_tier, hold_frames = self._tag_slot_tier.get(p_id, (0, 0))
            req_tier = 0
            while req_tier < 6:
                cand_y = max(min_y, base_y - req_tier * tier_step)
                if not _collides(QRectF(tx, cand_y, tag_w, tag_h), pad_x=8.0):
                    break
                req_tier += 1

            chosen_tier = req_tier
            if req_tier < prev_tier:
                can_drop = (hold_frames >= hold_required) and (
                    not _collides(QRectF(tx, max(min_y, base_y - req_tier * tier_step), tag_w, tag_h), pad_x=drop_clear_x)
                )
                if not can_drop:
                    keep_y = max(min_y, base_y - prev_tier * tier_step)
                    if not _collides(QRectF(tx, keep_y, tag_w, tag_h), pad_x=8.0):
                        chosen_tier = prev_tier
                        if advance_time:
                            hold_frames += 1
                    else:
                        chosen_tier = req_tier
                        hold_frames = 0
                else:
                    hold_frames = 0
            elif req_tier > prev_tier:
                hold_frames = 0
            else:
                if advance_time:
                    hold_frames = min(hold_frames + 1, 200)

            if chosen_tier != prev_tier:
                tier_changed_ids.add(p_id)
            self._tag_slot_tier[p_id] = (chosen_tier, hold_frames)

            ty = max(min_y, base_y - chosen_tier * tier_step)
            rect = QRectF(tx, ty, tag_w, tag_h)

            if _collides(rect, pad_x=6.0):
                for other in placed_rects:
                    if rect.intersects(other.adjusted(-6.0 * scale, -gap_y * 0.5, 6.0 * scale, gap_y * 0.5)):
                        nudge_x = other.right() + 10.0 * scale
                        if nudge_x + tag_w <= max_x_bound:
                            rect.moveLeft(nudge_x)
                        else:
                            rect.moveLeft(max(min_x, other.left() - tag_w - 10.0 * scale))
                        break

            placed_rects.append(rect)
            target_rects[p_id] = rect

        active_ids = set(target_rects.keys())
        for stale_id in list(self._smooth_tag_pos.keys()):
            if stale_id not in active_ids:
                del self._smooth_tag_pos[stale_id]
        for stale_id in list(self._smooth_anchor_y.keys()):
            if stale_id not in active_ids:
                del self._smooth_anchor_y[stale_id]
        for stale_id in list(self._tag_slot_tier.keys()):
            if stale_id not in active_ids:
                del self._tag_slot_tier[stale_id]

        tag_rects = {}
        snap_dist = 280.0 * scale
        for p_id, target in target_rects.items():
            tx, ty = target.left(), target.top()
            if p_id not in self._smooth_tag_pos:
                sx, sy = tx, ty
            else:
                px, py = self._smooth_tag_pos[p_id]
                if not advance_time:
                    sx, sy = px, py
                else:
                    dx, dy = tx - px, ty - py
                    if math.hypot(dx, dy) > snap_dist:
                        sx, sy = tx, ty
                    else:
                        sx = px if abs(dx) < dead_x else (px + dx * alpha_x)
                        if p_id in tier_changed_ids or abs(dy) >= tag_h * 0.55:
                            sy = py + dy * tier_alpha_y
                        else:
                            sy = py if abs(dy) < dead_y else (py + dy * alpha_y)
            self._smooth_tag_pos[p_id] = (sx, sy)
            tag_rects[p_id] = QRectF(sx, sy, target.width(), target.height())

        return tag_rects

    # ------------------------------------------------------------------
    # Team / Training-Ground Alliance Connectors
    # ------------------------------------------------------------------
    def _draw_team_energy_lines(self, painter, transformed, opacities, focused_num, scale: float):
        team_data = self.config.get("player_team_data", {})
        groups = {}

        for p_id, bbox in transformed.items():
            t_info = team_data.get(p_id, {})
            if not t_info.get("is_shared", False):
                continue
            tg_key = t_info.get("team_name") or t_info.get("team_abbr")
            if tg_key:
                cx = (bbox[0] + bbox[2]) * 0.5
                cy = bbox[1] + (bbox[3] - bbox[1]) * 0.22
                groups.setdefault(tg_key, []).append((p_id, QPointF(cx, cy), t_info))

        for tg_name, members in groups.items():
            if len(members) < 2:
                continue
            lead_num = str(min(int(m[0].split("_")[0]) for m in members))
            lead_rgb = KEIRIN_COLORS.get(lead_num, (250, 144, 0))
            is_black_lead = (lead_num == "2")

            members.sort(key=lambda m: m[1].x())
            for i in range(len(members) - 1):
                id1, p1, _ = members[i]
                id2, p2, _ = members[i + 1]
                dist = math.hypot(p2.x() - p1.x(), p2.y() - p1.y())

                dist_factor = max(0.80, min(1.0, 1.0 - max(0.0, dist - 400.0 * scale) / (2200.0 * scale)))
                pair_alpha = min(opacities.get(id1, 1.0), opacities.get(id2, 1.0)) * dist_factor
                if focused_num and (id1.split("_")[0] != focused_num and id2.split("_")[0] != focused_num):
                    pair_alpha *= 0.22
                if pair_alpha <= 0.03:
                    continue

                mid_x = (p1.x() + p2.x()) * 0.5
                mid_y = min(p1.y(), p2.y()) - min(62.0 * scale, dist * 0.11)
                path = QPainterPath(p1)
                path.quadTo(QPointF(mid_x, mid_y), p2)

                painter.setBrush(Qt.BrushStyle.NoBrush)

                # Thick high-contrast backing dashed stroke
                outline_col = (
                    QColor(255, 255, 255, int(230 * pair_alpha))
                    if is_black_lead
                    else QColor(0, 0, 0, int(230 * pair_alpha))
                )
                outline_pen = QPen(outline_col, max(4.0, 8.0 * scale), Qt.PenStyle.CustomDashLine, Qt.PenCapStyle.RoundCap)
                outline_pen.setDashPattern([2.2, 1.8])
                painter.setPen(outline_pen)
                painter.drawPath(path)

                # Core dashed stroke in lowest-bib rider color
                core_color = QColor(lead_rgb[0], lead_rgb[1], lead_rgb[2], int(250 * pair_alpha))
                core_pen = QPen(core_color, max(2.2, 4.2 * scale), Qt.PenStyle.CustomDashLine, Qt.PenCapStyle.RoundCap)
                core_pen.setDashPattern([3.6, 2.8])
                painter.setPen(core_pen)
                painter.drawPath(path)

    # ------------------------------------------------------------------
    # Ground Rings (Variant G — Dark-Backed for Bright Concrete Track)
    # ------------------------------------------------------------------
    def _draw_ground_rings(self, painter, transformed, opacities, focused_num, scale: float):
        for p_id, (x1, y1, x2, y2) in transformed.items():
            alpha = float(opacities.get(p_id, 1.0))
            bib_num = p_id.split("_")[0]
            if focused_num and focused_num != bib_num:
                alpha *= 0.3
            if alpha <= 0.03:
                continue

            rgb = KEIRIN_COLORS.get(bib_num, (250, 144, 0))
            cx = (x1 + x2) * 0.5
            cy = y2 - 2.0 * scale
            rx = max(24.0 * scale, (x2 - x1) * 0.54)
            ry = max(8.0 * scale, rx * 0.28)

            grad = QRadialGradient(QPointF(cx, cy), rx)
            grad.setColorAt(0.0, QColor(rgb[0], rgb[1], rgb[2], int(85 * alpha)))
            grad.setColorAt(1.0, QColor(rgb[0], rgb[1], rgb[2], 0))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(grad)
            painter.drawEllipse(QPointF(cx, cy), rx * 1.15, ry * 1.35)

            # Dark backing stroke protects #1 White & #5 Yellow on sunlit concrete
            back_w = max(3.5, (6.4 if focused_num == bib_num else 5.2) * scale)
            painter.setPen(QPen(QColor(0, 0, 0, int(215 * alpha)), back_w))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(QPointF(cx, cy), rx, ry)

            # High-contrast uniform color ring
            ring_w = max(2.0, (3.4 if focused_num == bib_num else 2.6) * scale)
            painter.setPen(QPen(QColor(rgb[0], rgb[1], rgb[2], int(245 * alpha)), ring_w))
            painter.drawEllipse(QPointF(cx, cy), rx, ry)

    # ------------------------------------------------------------------
    # PASS 1: High-Contrast Backed Leader Line & Helmet Anchor
    # ------------------------------------------------------------------
    def _draw_leader_line(self, painter, p_id, bbox, tag_rect: QRectF, alpha: float, scale: float, t_info=None):
        painter.save()
        painter.setOpacity(max(0.0, min(1.0, alpha)))

        x1, y1, x2, _ = bbox
        anchor_x = (x1 + x2) * 0.5
        anchor_y = y1 + 4.0 * scale
        bib_num = p_id.split("_")[0]
        rgb = KEIRIN_COLORS.get(bib_num, (250, 144, 0))
        is_spurt = bool(t_info and t_info.get("spurt"))

        tag_bottom_center = QPointF(tag_rect.center().x(), tag_rect.bottom())
        anchor_pt = QPointF(anchor_x, anchor_y)

        if anchor_y > tag_rect.bottom() + 4.0 * scale:
            # Thick black backing stroke
            painter.setPen(QPen(AJ_INK, max(3.2, 5.2 * scale), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawLine(tag_bottom_center, anchor_pt)
            # Crisp inner core stroke (Live-Red when spurting, pure white otherwise)
            core_col = AJ_LIVE_RED if is_spurt else AJ_CANVAS
            painter.setPen(QPen(core_col, max(1.6, 2.4 * scale), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawLine(tag_bottom_center, anchor_pt)

        # Anchor dot with solid black outline
        dot_r = max(3.5, (6.0 if is_spurt else 4.8) * scale)
        painter.setPen(QPen(AJ_INK, max(1.5, 2.2 * scale)))
        painter.setBrush(QColor(*rgb))
        painter.drawEllipse(anchor_pt, dot_r, dot_r)

        painter.restore()

    # ------------------------------------------------------------------
    # PASS 2: Senior-Friendly Opaque Al Jazeera Broadcast Tag
    # ------------------------------------------------------------------
    def _draw_player_tag(
        self,
        painter,
        p_id,
        tag_rect: QRectF,
        variant: str,
        alpha: float,
        is_focused: bool,
        fonts: dict,
        scale: float,
        t_info=None,
    ):
        painter.save()
        painter.setOpacity(max(0.0, min(1.0, alpha)))

        bib_num = p_id.split("_")[0]
        rgb = KEIRIN_COLORS.get(bib_num, (250, 144, 0))
        rider_color = QColor(*rgb)
        is_spurt = bool(t_info and t_info.get("spurt"))

        # Al Jazeera flat opaque white card with thick black border (radius 4px)
        radius = max(3.0, 4.0 * scale)
        border_w = max(2.0, (3.5 if is_focused else 2.5) * scale)
        border_col = AJ_PRIMARY if is_focused else AJ_INK
        self._draw_broadcast_card(painter, tag_rect, radius, border_col, border_w, scale)

        # Clip interior so square left color block fits cleanly inside rounded corners
        clip_path = QPainterPath()
        clip_path.addRoundedRect(tag_rect.adjusted(border_w * 0.4, border_w * 0.4, -border_w * 0.4, -border_w * 0.4), max(1.0, radius - 1.0), max(1.0, radius - 1.0))

        p_info = self.config.get("players", {}).get(p_id, {})
        name = (p_info.get("text1") or "").strip()

        painter.save()
        painter.setClipPath(clip_path)

        if variant == "B":
            self._draw_tag_content_b(painter, p_id, bib_num, rgb, rider_color, name, tag_rect, fonts, scale, is_spurt)
        else:
            self._draw_tag_content_broadcast(painter, p_id, bib_num, rgb, rider_color, name, tag_rect, fonts, scale, is_spurt)

        # Bottom Al Jazeera Live-Red spurt bar (4.5px at 1080p)
        if is_spurt:
            bar_h = max(3.0, 4.5 * scale)
            bar_x = tag_rect.left() + (44.0 * scale if variant != "B" else 0.0)
            bar_rect = QRectF(bar_x, tag_rect.bottom() - bar_h, max(10.0, tag_rect.right() - bar_x), bar_h)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(AJ_LIVE_RED)
            painter.drawRect(bar_rect)

        painter.restore()

        # Redraw crisp outer border on top of clipped interior
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(border_col, border_w))
        painter.drawRoundedRect(tag_rect, radius, radius)

        painter.restore()

    def _draw_tag_content_broadcast(self, painter, p_id, bib_num, rgb, rider_color, name, rect: QRectF, fonts, scale: float, is_spurt: bool):
        # Left solid full-height Keirin color bib block
        bib_w = 44.0 * scale
        bib_rect = QRectF(rect.left(), rect.top(), bib_w, rect.height())
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(rider_color)
        painter.drawRect(bib_rect)

        # Inner white rim for #2 Black so it never blends with the black outer border
        if bib_num == "2":
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(AJ_CANVAS, max(1.2, 1.8 * scale)))
            painter.drawRect(bib_rect.adjusted(2.5 * scale, 2.5 * scale, -2.5 * scale, -2.5 * scale))

        # Crisp black vertical separator between bib block and white name area
        painter.setPen(QPen(AJ_INK, max(1.5, 2.2 * scale)))
        painter.drawLine(QPointF(bib_rect.right(), rect.top()), QPointF(bib_rect.right(), rect.bottom()))

        # Giant WCAG AAA bib numeral
        painter.setFont(fonts["bib"])
        painter.setPen(_bib_text_color(bib_num, rgb))
        painter.drawText(bib_rect, Qt.AlignmentFlag.AlignCenter, bib_num)

        # Right-side optional spurt arrow + shared training-ground chip
        right_cursor = rect.right() - 10.0 * scale

        if is_spurt:
            fm_sp = QFontMetrics(fonts["spurt"])
            sp_w = fm_sp.horizontalAdvance("▲") + 4.0 * scale
            sp_rect = QRectF(right_cursor - sp_w, rect.top(), sp_w, rect.height())
            painter.setFont(fonts["spurt"])
            painter.setPen(AJ_LIVE_RED)
            painter.drawText(sp_rect, Qt.AlignmentFlag.AlignCenter, "▲")
            right_cursor = sp_rect.left() - 6.0 * scale

        t_info = self.config.get("player_team_data", {}).get(p_id, {})
        is_shared = bool(t_info.get("is_shared", False))
        abbr = (t_info.get("team_abbr") or "").strip()[:3]

        if is_shared and abbr:
            fm_chip = QFontMetrics(fonts["chip"])
            chip_w = fm_chip.horizontalAdvance(abbr) + 14.0 * scale
            chip_h = 28.0 * scale
            chip_rect = QRectF(right_cursor - chip_w, rect.center().y() - chip_h * 0.5, chip_w, chip_h)
            painter.setBrush(AJ_SOFT)
            painter.setPen(QPen(AJ_PRIMARY, max(1.5, 2.0 * scale)))
            painter.drawRoundedRect(chip_rect, max(2.0, 3.0 * scale), max(2.0, 3.0 * scale))
            painter.setFont(fonts["chip"])
            painter.setPen(AJ_INK)
            painter.drawText(chip_rect, Qt.AlignmentFlag.AlignCenter, abbr)
            right_cursor = chip_rect.left() - 8.0 * scale

        # Giant pure-black Korean name on 100% opaque white background
        label = name if name else f"{bib_num}번"
        name_x = bib_rect.right() + 10.0 * scale
        name_w = max(20.0 * scale, right_cursor - name_x)
        name_rect = QRectF(name_x, rect.top(), name_w, rect.height())
        fm_name = QFontMetrics(fonts["name"])
        elided = fm_name.elidedText(label, Qt.TextElideMode.ElideRight, int(name_w))
        painter.setFont(fonts["name"])
        painter.setPen(AJ_INK)
        painter.drawText(name_rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, elided)

    def _draw_tag_content_b(self, painter, p_id, bib_num, rgb, rider_color, name, rect: QRectF, fonts, scale: float, is_spurt: bool):
        team_info = self.config.get("player_team_data", {}).get(
            p_id, {"team_shape": "circle", "team_abbr": "개인", "is_shared": False}
        )
        is_shared = bool(team_info.get("is_shared", False))
        shape = team_info.get("team_shape", "circle")
        abbr = (team_info.get("team_abbr") or "개인").strip()[:3]

        # Left training-ground shape block
        s = 38.0 * scale
        bx = rect.left() + 8.0 * scale
        by = rect.top() + (rect.height() - s) * 0.5
        cx, cy = bx + s * 0.5, by + s * 0.5

        if is_shared:
            painter.setBrush(AJ_SOFT)
            painter.setPen(QPen(AJ_PRIMARY, max(1.8, 2.4 * scale), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            if shape == "square":
                painter.drawRoundedRect(QRectF(bx, by, s, s), 4.0 * scale, 4.0 * scale)
            elif shape == "triangle":
                poly = QPolygonF([QPointF(cx, by + 1.0), QPointF(bx + 1.0, by + s - 1.0), QPointF(bx + s - 1.0, by + s - 1.0)])
                painter.drawPolygon(poly)
            else:
                painter.drawEllipse(QRectF(bx, by, s, s))
            painter.setFont(fonts["chip"])
            painter.setPen(AJ_INK)
            painter.drawText(QRectF(bx, by + (3.0 * scale if shape == "triangle" else 0.0), s, s), Qt.AlignmentFlag.AlignCenter, abbr)
        else:
            painter.setBrush(AJ_SOFT)
            painter.setPen(QPen(AJ_HAIRLINE, max(1.0, 1.4 * scale)))
            painter.drawRoundedRect(QRectF(bx, by + 4.0 * scale, s, s - 8.0 * scale), 4.0 * scale, 4.0 * scale)
            painter.setFont(fonts["chip"])
            painter.setPen(AJ_SLATE)
            painter.drawText(QRectF(bx, by, s, s), Qt.AlignmentFlag.AlignCenter, abbr)

        # Unified high-contrast circular bib badge for ALL 1..7 numbers
        bib_d = 36.0 * scale
        bib_rect = QRectF(bx + s + 8.0 * scale, rect.center().y() - bib_d * 0.5, bib_d, bib_d)
        painter.setBrush(rider_color)
        painter.setPen(QPen(AJ_INK, max(1.5, 2.0 * scale)))
        painter.drawEllipse(bib_rect)
        if bib_num == "2":
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(AJ_CANVAS, max(1.2, 1.5 * scale)))
            painter.drawEllipse(bib_rect.adjusted(2.0 * scale, 2.0 * scale, -2.0 * scale, -2.0 * scale))

        painter.setFont(fonts["bib"])
        painter.setPen(_bib_text_color(bib_num, rgb))
        painter.drawText(bib_rect, Qt.AlignmentFlag.AlignCenter, bib_num)

        right_cursor = rect.right() - 10.0 * scale
        if is_spurt:
            fm_sp = QFontMetrics(fonts["spurt"])
            sp_w = fm_sp.horizontalAdvance("▲") + 4.0 * scale
            sp_rect = QRectF(right_cursor - sp_w, rect.top(), sp_w, rect.height())
            painter.setFont(fonts["spurt"])
            painter.setPen(AJ_LIVE_RED)
            painter.drawText(sp_rect, Qt.AlignmentFlag.AlignCenter, "▲")
            right_cursor = sp_rect.left() - 6.0 * scale

        label = name if name else f"{bib_num}번"
        name_x = bib_rect.right() + 10.0 * scale
        name_w = max(20.0 * scale, right_cursor - name_x)
        name_rect = QRectF(name_x, rect.top(), name_w, rect.height())
        fm_name = QFontMetrics(fonts["name"])
        elided = fm_name.elidedText(label, Qt.TextElideMode.ElideRight, int(name_w))
        painter.setFont(fonts["name"])
        painter.setPen(AJ_INK)
        painter.drawText(name_rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, elided)

    # ------------------------------------------------------------------
    # Off-Track HUD: Al Jazeera TV Lower-Third Focus Card (Title Safe 5%)
    # ------------------------------------------------------------------
    def _draw_focus_card(self, painter, video_rect: QRectF, focused_num: str, fonts: dict, scale: float, telemetry=None):
        players_cfg = self.config.get("players", {})
        target_id = None
        for p_id in players_cfg.keys():
            if p_id.split("_")[0] == focused_num:
                target_id = p_id
                break
        if not target_id:
            return

        p_info = players_cfg[target_id]
        name = (p_info.get("text1") or f"{focused_num}번 선수").strip()
        sub_info = (p_info.get("text2") or "").strip()
        team_name = (p_info.get("team_name") or "개인").strip()
        t_tel = telemetry.get(target_id) if telemetry else None
        is_spurt = bool(t_tel and t_tel.get("spurt"))

        rgb = KEIRIN_COLORS.get(focused_num, (250, 144, 0))
        card_w = min(video_rect.width() * 0.90, 480.0 * scale)
        card_h = 104.0 * scale
        bottom_margin = max(20.0, video_rect.height() * 0.05)  # Title Safe 90%

        rect = QRectF(
            video_rect.left() + (video_rect.width() - card_w) * 0.5,
            video_rect.bottom() - card_h - bottom_margin,
            card_w,
            card_h,
        )

        radius = max(3.0, 5.0 * scale)
        border_w = max(2.2, 3.0 * scale)
        self._draw_broadcast_card(painter, rect, radius, AJ_INK, border_w, scale)

        # Left Al Jazeera signature orange vertical stripe
        stripe_w = max(5.0, 8.0 * scale)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(AJ_PRIMARY)
        painter.drawRect(QRectF(rect.left() + border_w * 0.5, rect.top() + border_w * 0.5, stripe_w, rect.height() - border_w))

        # Large high-contrast Keirin uniform number block
        badge_s = 64.0 * scale
        badge_rect = QRectF(rect.left() + stripe_w + 16.0 * scale, rect.center().y() - badge_s * 0.5, badge_s, badge_s)
        painter.setBrush(QColor(*rgb))
        painter.setPen(QPen(AJ_INK, max(1.8, 2.4 * scale)))
        painter.drawRoundedRect(badge_rect, max(3.0, 4.0 * scale), max(3.0, 4.0 * scale))
        if focused_num == "2":
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(AJ_CANVAS, max(1.2, 1.8 * scale)))
            painter.drawRoundedRect(badge_rect.adjusted(2.5 * scale, 2.5 * scale, -2.5 * scale, -2.5 * scale), 2.5 * scale, 2.5 * scale)

        painter.setFont(fonts["focus_num"])
        painter.setPen(_bib_text_color(focused_num, rgb))
        painter.drawText(badge_rect, Qt.AlignmentFlag.AlignCenter, focused_num)

        # Right Spurt Badge (if active)
        right_limit = rect.right() - 16.0 * scale
        if is_spurt:
            sp_w = 96.0 * scale
            sp_h = 36.0 * scale
            sp_rect = QRectF(right_limit - sp_w, rect.center().y() - sp_h * 0.5, sp_w, sp_h)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(AJ_LIVE_RED)
            painter.drawRoundedRect(sp_rect, max(2.0, 4.0 * scale), max(2.0, 4.0 * scale))
            painter.setFont(fonts["chip"])
            painter.setPen(AJ_ON_PRIMARY)
            painter.drawText(sp_rect, Qt.AlignmentFlag.AlignCenter, "▲ 스퍼트")
            right_limit = sp_rect.left() - 12.0 * scale

        # Center Name + Meta (pure black / charcoal on white)
        info_x = badge_rect.right() + 16.0 * scale
        info_w = max(40.0 * scale, right_limit - info_x)

        name_rect = QRectF(info_x, rect.top() + 14.0 * scale, info_w, 42.0 * scale)
        fm_fn = QFontMetrics(fonts["focus_name"])
        elided_name = fm_fn.elidedText(name, Qt.TextElideMode.ElideRight, int(info_w))
        painter.setFont(fonts["focus_name"])
        painter.setPen(AJ_INK)
        painter.drawText(name_rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, elided_name)

        meta_parts = [team_name]
        if sub_info:
            meta_parts.append(sub_info)
        meta_str = " · ".join(meta_parts)
        meta_rect = QRectF(info_x, rect.top() + 58.0 * scale, info_w, 30.0 * scale)
        fm_fm = QFontMetrics(fonts["focus_meta"])
        elided_meta = fm_fm.elidedText(meta_str, Qt.TextElideMode.ElideRight, int(info_w))
        painter.setFont(fonts["focus_meta"])
        painter.setPen(AJ_CHARCOAL)
        painter.drawText(meta_rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, elided_meta)

        # Crisp outer border over stripe
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(AJ_INK, border_w))
        painter.drawRoundedRect(rect, radius, radius)

    # ------------------------------------------------------------------
    # Shared Opaque Broadcast Card Primitive (Al Jazeera DESIGN.md)
    # ------------------------------------------------------------------
    def _draw_broadcast_card(self, painter, rect: QRectF, radius: float, border_color: QColor, border_w: float, scale: float):
        # Grounded hard drop shadow for clear figure-ground separation over bright video
        shadow_offset = max(2.5, 4.5 * scale)
        shadow_rect = rect.translated(0, shadow_offset)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(0, 0, 0, 140))
        painter.drawRoundedRect(shadow_rect, radius, radius)

        # 100% opaque white broadcast paper fill
        painter.setBrush(AJ_CANVAS)
        painter.setPen(QPen(border_color, border_w))
        painter.drawRoundedRect(rect, radius, radius)

    # ------------------------------------------------------------------
    # Preview-ONLY Operator Diagnostic Overlays (NEVER exposed on-air)
    # ------------------------------------------------------------------
    def _draw_preview_confusion_ring(self, painter, tag_rect: QRectF, text: str, font: QFont, scale: float):
        painter.save()
        ring_pen = QPen(AJ_PRIMARY, max(2.0, 2.8 * scale), Qt.PenStyle.DashLine)
        painter.setPen(ring_pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(tag_rect.adjusted(-4.0 * scale, -4.0 * scale, 4.0 * scale, 4.0 * scale), 6.0 * scale, 6.0 * scale)

        fm = QFontMetrics(font)
        bw = fm.horizontalAdvance(text) + 12.0 * scale
        bh = max(18.0, 22.0 * scale)
        badge_rect = QRectF(tag_rect.center().x() - bw * 0.5, tag_rect.top() - bh - 5.0 * scale, bw, bh)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(AJ_PRIMARY)
        painter.drawRoundedRect(badge_rect, 4.0 * scale, 4.0 * scale)
        painter.setFont(font)
        painter.setPen(AJ_INK)
        painter.drawText(badge_rect, Qt.AlignmentFlag.AlignCenter, text)
        painter.restore()

    def _draw_preview_debug_boxes(self, painter, debug_boxes: list, sx: float, sy: float, ox: int, oy: int, font: QFont, scale: float):
        painter.save()
        box_pen = QPen(QColor(34, 211, 238, 220), max(1.2, 1.8 * scale), Qt.PenStyle.DashLine)
        fm = QFontMetrics(font)
        for label, conf, xyxy in debug_boxes:
            x1 = float(xyxy[0]) * sx + ox
            y1 = float(xyxy[1]) * sy + oy
            x2 = float(xyxy[2]) * sx + ox
            y2 = float(xyxy[3]) * sy + oy
            r = QRectF(x1, y1, max(4.0, x2 - x1), max(4.0, y2 - y1))
            painter.setPen(box_pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(r)

            txt = f"{label.split('_')[0]} ({conf:.2f})"
            tw = fm.horizontalAdvance(txt) + 8.0 * scale
            th = max(16.0, 20.0 * scale)
            lbl_rect = QRectF(x1, max(0.0, y1 - th), tw, th)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(8, 145, 178, 215))
            painter.drawRect(lbl_rect)
            painter.setFont(font)
            painter.setPen(AJ_ON_PRIMARY)
            painter.drawText(lbl_rect, Qt.AlignmentFlag.AlignCenter, txt)
        painter.restore()

    def _draw_preview_safe_guides(self, painter, video_rect: QRectF, font: QFont, scale: float):
        painter.save()
        # Action Safe (93% -> 3.5% margin)
        ax = video_rect.width() * 0.035
        ay = video_rect.height() * 0.035
        action_rect = video_rect.adjusted(ax, ay, -ax, -ay)
        pen_a = QPen(QColor(56, 189, 248, 140), 1.2, Qt.PenStyle.DashLine)
        pen_a.setCosmetic(True)
        painter.setPen(pen_a)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(action_rect)

        # Title Safe (90% -> 5% margin)
        tx = video_rect.width() * 0.05
        ty = video_rect.height() * 0.05
        title_rect = video_rect.adjusted(tx, ty, -tx, -ty)
        pen_t = QPen(QColor(250, 204, 21, 185), 1.4, Qt.PenStyle.DashLine)
        pen_t.setCosmetic(True)
        painter.setPen(pen_t)
        painter.drawRect(title_rect)

        painter.setFont(font)
        painter.setPen(QColor(250, 204, 21, 220))
        painter.drawText(
            QRectF(title_rect.left() + 6, title_rect.top() + 2, 180, 22),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            "Title Safe 90% (Preview Only)",
        )
        painter.restore()
