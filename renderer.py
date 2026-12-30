import json
import math
from pathlib import Path
import sys
import cv2
import numpy as np

from PyQt6.QtCore import Qt, QRectF, QPointF
from PyQt6.QtGui import (
    QColor, QFont, QFontMetrics, QImage, QPainter, QPainterPath, QPen,
    QPolygonF
)

BASE_DIR = Path(__file__).resolve().parent

# Korean broadcast sans + Roboto tabular numerals (Al Jazeera DESIGN.md adaptation)
DEFAULT_FONT = "Malgun Gothic" if sys.platform == "win32" else "Apple SD Gothic Neo"
LATIN_FONT = "Roboto" if sys.platform != "win32" else "Segoe UI"


def _load_design_colors() -> dict:
    defaults = {
        "primary": "#fa9000",       # Al Jazeera broadcast orange
        "on-primary": "#ffffff",
        "ink": "#000000",           # Pure black high-contrast ink
        "charcoal": "#333333",
        "slate": "#595959",
        "canvas": "#ffffff",        # 100% opaque white card
        "soft": "#f0f0f0",          # Neutral chip fill
        "hairline": "#d8d8d8",
        "rail-teal": "#00cbca",     # Al Jazeera secondary alliance rail
        "select-gold": "#ffc500",   # Al Jazeera tertiary alliance rail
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
AJ_INK = QColor(_TOKENS["ink"])
AJ_CHARCOAL = QColor(_TOKENS["charcoal"])
AJ_SLATE = QColor(_TOKENS["slate"])
AJ_CANVAS = QColor(_TOKENS["canvas"])
AJ_SOFT = QColor(_TOKENS["soft"])
AJ_HAIRLINE = QColor(_TOKENS["hairline"])
AJ_ALLIANCE_PALETTE = [
    QColor(_TOKENS["primary"]),      # #fa9000 Al Jazeera Broadcast Orange
    QColor(_TOKENS["rail-teal"]),    # #00cbca Broadcast Cyan
    QColor(_TOKENS["select-gold"]),  # #ffc500 Broadcast Gold
]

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
    Senior-friendly Flat On-Air Broadcast Renderer based on Al Jazeera DESIGN.md:
    - 100% opaque flat white (#ffffff) cards with crisp black (#000000) outlines (no drop shadow)
    - Uniform 3-character Korean name width (automatic expansion for 4+ character names)
    - Single 1920x1080 logical layout calculation per frame (zero multi-window jitter)
    - 2-Pass rendering: all leader lines strictly beneath all rider tags
    - Zero rank calculation or spurt overlay clutter
    """

    LOGICAL_W = 1920.0
    LOGICAL_H = 1080.0

    def __init__(self, config):
        self.config = config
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
        """Clear temporal smoothing state (e.g., race switch, cut, or seek)."""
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
        video_w: int = None,
        video_h: int = None,
        is_preview: bool = False,
        debug_boxes: list = None,
    ):
        ui_state = ui_state or {}
        show_overlays = ui_state.get("show_overlays", True)

        opacities = opacities or {p_id: 1.0 for p_id in bboxes}
        variant = ui_state.get("design_variant", self.config.get("design_variant", "A"))
        show_team_lines = ui_state.get("show_team_lines", True)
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
                self.update_layout(src_w, src_h, active_bboxes, ui_state=ui_state, advance_time=True)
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

            # Team / training-ground alliance broadcast arcs underneath leader lines and tags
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
                )

            # PASS 2: Draw ALL opaque flat broadcast rider tags on top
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
                )

        # Off-track HUD: Al Jazeera Flat Broadcast Focus Card (bottom-center, Title Safe 5%)
        if show_overlays and focused_num and focused_num not in muted_nums:
            self._draw_focus_card(painter, video_rect, focused_num, fonts, scale)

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
    ) -> QImage:
        """Render overlays onto a transparent RGBA canvas for NDI / Alpha streaming."""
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
            video_w=width,
            video_h=height,
        )
        painter.end()
        return qimg.convertToFormat(QImage.Format.Format_RGBA8888)

    # ------------------------------------------------------------------
    # Anti-Overlap Layout (Unified Sticky 2-Tier Zigzag + 3-Char Width)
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
        stabilize_strong: bool = True,
        advance_time: bool = True,
    ):
        players_cfg = self.config.get("players", {})
        team_data = self.config.get("player_team_data", {})
        fm_name = QFontMetrics(fonts["name"])
        fm_chip = QFontMetrics(fonts["chip"])

        # Fixed 3-character Korean reference width; only 4+ character names expand as exception
        w_3char = fm_name.horizontalAdvance("가나다") * 1.05

        tag_h = (58.0 if variant == "B" else 54.0) * scale
        margin_x = max(12.0, video_rect.width() * 0.035)
        margin_y = max(12.0, video_rect.height() * 0.035)
        gap_y = 10.0 * scale
        tier_step = tag_h + gap_y

        min_x = video_rect.left() + margin_x
        max_x_bound = video_rect.right() - margin_x
        min_y = video_rect.top() + margin_y
        max_y_bound = video_rect.bottom() - margin_y

        # Calm hysteresis for returning from Tier 1 -> Tier 0 when truly clear (~0.4s)
        drop_hold_required = 14 if stabilize_strong else 8
        drop_clear_x = 32.0 * scale
        pad_x_tier = 10.0 * scale

        # Continuous soft-knee smoothing (ZERO hard deadzone freeze -> full video FPS silky motion!)
        # X axis: bbox is already OneEuro-filtered, so follow responsively every single frame
        x_alpha_min = 0.30 if stabilize_strong else 0.48
        x_alpha_max = 0.68 if stabilize_strong else 0.85
        x_knee_px = 14.0 * scale
        # Y axis: strongly calm against helmet bobbing via quadratic soft-knee, never stair-stepping
        y_knee_px = (28.0 if stabilize_strong else 14.0) * scale
        y_alpha_min = 0.015 if stabilize_strong else 0.04
        y_alpha_max = 0.095 if stabilize_strong else 0.16
        # Crisp vertical tier glide (finishes in ~6 frames without lingering halfway)
        tier_alpha_y = 0.26 if stabilize_strong else 0.36

        # Use a unified horizontal rail baseline whenever riders are roughly on one horizontal band
        # (standard side-panning broadcast view) or skyline_rail is toggled on.
        all_y1 = [b[1] for b in transformed.values()]
        peloton_span_y = (max(all_y1) - min(all_y1)) if len(all_y1) >= 2 else 0.0
        use_unified_rail = skyline_rail or (peloton_span_y <= 185.0 * scale)

        rail_base_y = None
        if use_unified_rail and all_y1:
            peloton_top = min(all_y1)
            raw_rail_y = max(min_y + tier_step, min(max_y_bound - tag_h, peloton_top - tag_h - 32.0 * scale))
            if self._smooth_rail_y is None or abs(raw_rail_y - self._smooth_rail_y) > 260.0 * scale:
                self._smooth_rail_y = raw_rail_y
            elif advance_time:
                rdy = raw_rail_y - self._smooth_rail_y
                r_ratio = min(1.0, abs(rdy) / y_knee_px)
                r_alpha = y_alpha_min + (y_alpha_max - y_alpha_min) * (r_ratio * r_ratio)
                self._smooth_rail_y += rdy * r_alpha
            rail_base_y = self._smooth_rail_y
        else:
            self._smooth_rail_y = None

        # Precompute horizontal geometry (tx, tag_w) and per-rider base_y
        geom = {}
        for p_id, (x1, y1, x2, y2) in transformed.items():
            cx = (x1 + x2) * 0.5
            bib_num = p_id.split("_")[0]
            p_info = players_cfg.get(p_id, {})
            t_info = team_data.get(p_id, {})
            name = (p_info.get("text1") or "").strip()
            is_shared = bool(t_info.get("is_shared", False))
            abbr = (t_info.get("team_abbr") or "").strip()[:3]

            label = name if name else f"{bib_num}번"
            # Uniform 3-character width; expand only when rider name is 4+ characters
            name_slot_w = w_3char if len(label) <= 3 else (fm_name.horizontalAdvance(label) * 1.06)

            if variant == "B":
                shape_w = 38.0 * scale
                bib_w = 36.0 * scale
                tag_w = 8.0 * scale + shape_w + 8.0 * scale + bib_w + 10.0 * scale + name_slot_w + 12.0 * scale
            else:
                bib_w = 44.0 * scale
                left_pad = 10.0 * scale
                if is_shared and abbr:
                    chip_w = fm_chip.horizontalAdvance(abbr) * 1.06 + 14.0 * scale
                    tag_w = bib_w + left_pad + name_slot_w + 7.0 * scale + chip_w + 8.0 * scale
                else:
                    tag_w = bib_w + left_pad + name_slot_w + 12.0 * scale

            tx = max(min_x, min(max_x_bound - tag_w, cx - tag_w * 0.5))

            raw_base_y = max(min_y, min(max_y_bound - tag_h, y1 - tag_h - 26.0 * scale))
            if p_id not in self._smooth_anchor_y or abs(raw_base_y - self._smooth_anchor_y[p_id]) > 240.0 * scale:
                self._smooth_anchor_y[p_id] = raw_base_y
            elif advance_time:
                ady = raw_base_y - self._smooth_anchor_y[p_id]
                a_ratio = min(1.0, abs(ady) / y_knee_px)
                a_alpha = y_alpha_min + (y_alpha_max - y_alpha_min) * (a_ratio * a_ratio)
                self._smooth_anchor_y[p_id] += ady * a_alpha

            base_y = rail_base_y if rail_base_y is not None else self._smooth_anchor_y[p_id]
            geom[p_id] = (tx, tag_w, base_y)

        # Sort spatially LEFT -> RIGHT (never by bib number, preventing arbitrary floor flips)
        ordered = sorted(geom.keys(), key=lambda pid: (geom[pid][0], pid))

        def _collides_list(cand: QRectF, rect_list: list, px: float = pad_x_tier, py: float = gap_y * 0.85) -> bool:
            for other in rect_list:
                if cand.intersects(other.adjusted(-px, -py, px, py)):
                    return True
            return False

        # Sticky 2-Tier Zigzag: preserve each rider's current floor (0 or 1) whenever collision-free,
        # so crossing riders stay on their established floors instead of swapping up/down.
        placed_rects = []
        target_rects = {}
        tier_changed_ids = set()

        for p_id in ordered:
            tx, tag_w, base_y = geom[p_id]
            prev_tier, clear_frames = self._tag_slot_tier.get(p_id, (0, 0))

            # Check if Tier 0 is globally wide-open across all other riders' X spans
            # (so an isolated rider on Tier 1 cleanly settles back down to Tier 0).
            t0_globally_open = True
            for other_id, (otx, otw, _) in geom.items():
                if other_id == p_id:
                    continue
                if not (tx + tag_w + drop_clear_x < otx or tx > otx + otw + drop_clear_x):
                    t0_globally_open = False
                    break

            if prev_tier == 1:
                if t0_globally_open:
                    if advance_time:
                        clear_frames = min(clear_frames + 1, 100)
                else:
                    clear_frames = 0
                if t0_globally_open and clear_frames >= drop_hold_required:
                    pref_tiers = (0, 1, 2, 3, 4)
                else:
                    # Sticky: keep Tier 1 before trying Tier 0 (avoids swapping with Tier 0 neighbor)
                    pref_tiers = (1, 0, 2, 3, 4)
            else:
                clear_frames = 0
                pref_tiers = (0, 1, 2, 3, 4)

            chosen_tier = None
            chosen_rect = None
            for t in pref_tiers:
                cand_y = max(min_y, base_y - t * tier_step)
                cand_rect = QRectF(tx, cand_y, tag_w, tag_h)
                if not _collides_list(cand_rect, placed_rects, px=pad_x_tier):
                    chosen_tier = t
                    chosen_rect = cand_rect
                    break

            if chosen_rect is None:
                chosen_tier = 0
                chosen_rect = self._find_clear_slot(
                    QRectF(tx, base_y, tag_w, tag_h),
                    placed_rects,
                    tier_step,
                    min_x,
                    max_x_bound,
                    min_y,
                    max_y_bound,
                    scale,
                )

            if chosen_tier != prev_tier:
                tier_changed_ids.add(p_id)
                clear_frames = 0
            self._tag_slot_tier[p_id] = (chosen_tier, clear_frames)

            placed_rects.append(chosen_rect)
            target_rects[p_id] = chosen_rect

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
                        # Continuous velocity-adaptive X tracking: never freezes for a frame
                        x_ratio = min(1.0, abs(dx) / x_knee_px)
                        eff_ax = x_alpha_min + (x_alpha_max - x_alpha_min) * x_ratio
                        sx = px + dx * eff_ax
                        if p_id in tier_changed_ids or abs(dy) >= tag_h * 0.30:
                            sy = py + dy * tier_alpha_y
                        else:
                            y_ratio = min(1.0, abs(dy) / y_knee_px)
                            eff_ay = y_alpha_min + (y_alpha_max - y_alpha_min) * (y_ratio * y_ratio)
                            sy = py + dy * eff_ay
            self._smooth_tag_pos[p_id] = (sx, sy)
            tag_rects[p_id] = QRectF(sx, sy, target.width(), target.height())

        # Gentle anti-overlap guard: if a mid-glide tag briefly touches an already-placed tag,
        # advance it straight to its guaranteed-clear target Y instead of teleporting to an extra tier!
        final_placed = []
        for p_id in ordered:
            rect = QRectF(tag_rects[p_id])
            if _collides_list(rect, final_placed, px=5.0 * scale, py=gap_y * 0.5):
                t_rect = target_rects[p_id]
                cand = QRectF(rect.left(), t_rect.top(), rect.width(), rect.height())
                if not _collides_list(cand, final_placed, px=5.0 * scale, py=gap_y * 0.5):
                    rect = cand
                    self._smooth_tag_pos[p_id] = (rect.left(), rect.top())
                elif not _collides_list(t_rect, final_placed, px=5.0 * scale, py=gap_y * 0.5):
                    rect = QRectF(t_rect)
                    self._smooth_tag_pos[p_id] = (rect.left(), rect.top())
                else:
                    rect = self._find_clear_slot(rect, final_placed, tier_step, min_x, max_x_bound, min_y, max_y_bound, scale)
            final_placed.append(rect)
            tag_rects[p_id] = rect

        return tag_rects

    @staticmethod
    def _find_clear_slot(
        rect: QRectF,
        placed: list,
        tier_step: float,
        min_x: float,
        max_x_bound: float,
        min_y: float,
        max_y_bound: float,
        scale: float,
    ) -> QRectF:
        """Search non-overlapping vertical & horizontal slots closest to rect without oscillating."""
        pad = 6.0 * scale
        w, h = rect.width(), rect.height()
        ox, oy = rect.left(), rect.top()

        def _is_clear(cand: QRectF) -> bool:
            for other in placed:
                if cand.intersects(other.adjusted(-pad, -pad, pad, pad)):
                    return False
            return True

        # 1. Try vertical tiers (preferring upward, then downward) at current X
        for k in (-1, -2, 1, -3, 2, -4, 3, -5):
            ny = oy + k * tier_step
            if min_y <= ny <= max_y_bound - h:
                cand = QRectF(ox, ny, w, h)
                if _is_clear(cand):
                    return cand

        # 2. Try horizontal shifts next to blocking rects at current Y or ±1 tier
        for dy in (0.0, -tier_step, tier_step):
            ny = max(min_y, min(max_y_bound - h, oy + dy))
            for other in placed:
                for nx in (other.right() + pad + 2.0 * scale, other.left() - w - pad - 2.0 * scale):
                    if min_x <= nx <= max_x_bound - w:
                        cand = QRectF(nx, ny, w, h)
                        if _is_clear(cand):
                            return cand

        # 3. Last-resort clamped nudge
        return QRectF(max(min_x, min(max_x_bound - w, ox)), max(min_y, min(max_y_bound - h, oy)), w, h)

    # ------------------------------------------------------------------
    # Team / Training-Ground Broadcast Alliance Ribbon Arcs
    # ------------------------------------------------------------------
    def _alliance_color_map(self) -> dict:
        """Deterministically map each shared training ground to an Al Jazeera alliance color."""
        team_data = self.config.get("player_team_data", {})
        color_map = {}
        for p_id in sorted(team_data.keys()):
            t_info = team_data.get(p_id, {})
            if not t_info.get("is_shared", False):
                continue
            tg_key = t_info.get("team_name") or t_info.get("team_abbr")
            if tg_key and tg_key not in color_map:
                color_map[tg_key] = AJ_ALLIANCE_PALETTE[len(color_map) % len(AJ_ALLIANCE_PALETTE)]
        return color_map

    def _draw_team_energy_lines(self, painter, transformed, opacities, focused_num, scale: float):
        """
        Draw thick, high-contrast broadcast alliance ribbon arcs between riders
        sharing the same non-solo training ground (2+ riders):
        - Thick black outer casing (14.5px @ 1080p) for sunlit track legibility
        - Vivid Al Jazeera token solid core band (9.0px @ 1080p), color-matched to tag chips
        - Crisp white dashed inner centerline + endpoint uniform nodes
        """
        team_data = self.config.get("player_team_data", {})
        color_map = self._alliance_color_map()
        groups = {}
        group_order = []

        for p_id, bbox in transformed.items():
            t_info = team_data.get(p_id, {})
            if not t_info.get("is_shared", False):
                continue
            tg_key = t_info.get("team_name") or t_info.get("team_abbr")
            if tg_key:
                if tg_key not in groups:
                    groups[tg_key] = []
                    group_order.append(tg_key)
                cx = (bbox[0] + bbox[2]) * 0.5
                cy = bbox[1] + (bbox[3] - bbox[1]) * 0.30
                groups[tg_key].append((p_id, QPointF(cx, cy), t_info))

        for g_idx, tg_name in enumerate(group_order):
            members = groups[tg_name]
            if len(members) < 2:
                continue

            accent = color_map.get(tg_name, AJ_ALLIANCE_PALETTE[g_idx % len(AJ_ALLIANCE_PALETTE)])
            members.sort(key=lambda m: m[1].x())

            for i in range(len(members) - 1):
                id1, p1, _ = members[i]
                id2, p2, _ = members[i + 1]
                dist = math.hypot(p2.x() - p1.x(), p2.y() - p1.y())

                dist_factor = max(0.84, min(1.0, 1.0 - max(0.0, dist - 450.0 * scale) / (2400.0 * scale)))
                pair_alpha = min(opacities.get(id1, 1.0), opacities.get(id2, 1.0)) * dist_factor
                if focused_num and (id1.split("_")[0] != focused_num and id2.split("_")[0] != focused_num):
                    pair_alpha *= 0.25
                if pair_alpha <= 0.03:
                    continue

                painter.save()
                painter.setOpacity(max(0.0, min(1.0, pair_alpha)))

                # Smooth elevated quadratic Bezier arch between allied riders
                ctrl_x = (p1.x() + p2.x()) * 0.5
                arc_lift = min(76.0 * scale, max(24.0 * scale, dist * 0.14))
                ctrl_y = min(p1.y(), p2.y()) - arc_lift
                ctrl_pt = QPointF(ctrl_x, ctrl_y)

                path = QPainterPath(p1)
                path.quadTo(ctrl_pt, p2)

                painter.setBrush(Qt.BrushStyle.NoBrush)

                # 1. Thick solid black outer casing (14.5px @ 1080p)
                casing_w = max(6.5, 14.5 * scale)
                painter.setPen(QPen(AJ_INK, casing_w, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                painter.drawPath(path)

                # 2. Bold solid vivid broadcast ribbon core (9.0px @ 1080p)
                core_w = max(4.0, 9.0 * scale)
                painter.setPen(QPen(accent, core_w, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                painter.drawPath(path)

                # 3. Crisp white directional dashed centerline (2.6px @ 1080p)
                dash_w = max(1.3, 2.6 * scale)
                dash_pen = QPen(AJ_CANVAS, dash_w, Qt.PenStyle.CustomDashLine, Qt.PenCapStyle.RoundCap)
                dash_pen.setDashPattern([4.5, 4.2])
                painter.setPen(dash_pen)
                painter.drawPath(path)

                # 4. High-contrast endpoint anchor nodes on both allied riders
                for rid, pt in ((id1, p1), (id2, p2)):
                    b_num = rid.split("_")[0]
                    r_rgb = KEIRIN_COLORS.get(b_num, (250, 144, 0))
                    node_r = max(4.5, 8.2 * scale)
                    painter.setPen(QPen(AJ_INK, max(2.0, 3.0 * scale)))
                    painter.setBrush(QColor(*r_rgb))
                    painter.drawEllipse(pt, node_r, node_r)
                    if b_num == "2":
                        painter.setPen(QPen(AJ_CANVAS, max(1.0, 1.5 * scale)))
                        painter.setBrush(Qt.BrushStyle.NoBrush)
                        painter.drawEllipse(pt, node_r - 2.0 * scale, node_r - 2.0 * scale)

                painter.restore()

    # ------------------------------------------------------------------
    # PASS 1: High-Contrast White/Black Leader Line & Helmet Anchor
    # ------------------------------------------------------------------
    def _draw_leader_line(self, painter, p_id, bbox, tag_rect: QRectF, alpha: float, scale: float):
        painter.save()
        painter.setOpacity(max(0.0, min(1.0, alpha)))

        x1, y1, x2, _ = bbox
        anchor_x = (x1 + x2) * 0.5
        anchor_y = y1 + 4.0 * scale
        bib_num = p_id.split("_")[0]
        rgb = KEIRIN_COLORS.get(bib_num, (250, 144, 0))

        tag_bottom_center = QPointF(tag_rect.center().x(), tag_rect.bottom())
        anchor_pt = QPointF(anchor_x, anchor_y)

        if anchor_y > tag_rect.bottom() + 4.0 * scale:
            # Always clean black-backed pure white leader line
            painter.setPen(QPen(AJ_INK, max(3.2, 5.2 * scale), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawLine(tag_bottom_center, anchor_pt)
            painter.setPen(QPen(AJ_CANVAS, max(1.6, 2.4 * scale), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawLine(tag_bottom_center, anchor_pt)

        dot_r = max(3.5, 4.8 * scale)
        painter.setPen(QPen(AJ_INK, max(1.5, 2.2 * scale)))
        painter.setBrush(QColor(*rgb))
        painter.drawEllipse(anchor_pt, dot_r, dot_r)

        painter.restore()

    # ------------------------------------------------------------------
    # PASS 2: Senior-Friendly Flat Al Jazeera Broadcast Tag (No Shadow)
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
    ):
        painter.save()
        painter.setOpacity(max(0.0, min(1.0, alpha)))

        bib_num = p_id.split("_")[0]
        rgb = KEIRIN_COLORS.get(bib_num, (250, 144, 0))
        rider_color = QColor(*rgb)

        radius = max(3.0, 4.0 * scale)
        border_w = max(2.0, (3.5 if is_focused else 2.5) * scale)
        border_col = AJ_PRIMARY if is_focused else AJ_INK
        self._draw_broadcast_card(painter, tag_rect, radius, border_col, border_w)

        clip_path = QPainterPath()
        clip_path.addRoundedRect(
            tag_rect.adjusted(border_w * 0.4, border_w * 0.4, -border_w * 0.4, -border_w * 0.4),
            max(1.0, radius - 1.0),
            max(1.0, radius - 1.0),
        )

        p_info = self.config.get("players", {}).get(p_id, {})
        name = (p_info.get("text1") or "").strip()

        painter.save()
        painter.setClipPath(clip_path)

        if variant == "B":
            self._draw_tag_content_b(painter, p_id, bib_num, rgb, rider_color, name, tag_rect, fonts, scale)
        else:
            self._draw_tag_content_broadcast(painter, p_id, bib_num, rgb, rider_color, name, tag_rect, fonts, scale)

        painter.restore()

        # Crisp flat outer border on top
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(border_col, border_w))
        painter.drawRoundedRect(tag_rect, radius, radius)

        painter.restore()

    def _draw_tag_content_broadcast(self, painter, p_id, bib_num, rgb, rider_color, name, rect: QRectF, fonts, scale: float):
        # Left solid full-height Keirin color bib block
        bib_w = 44.0 * scale
        bib_rect = QRectF(rect.left(), rect.top(), bib_w, rect.height())
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(rider_color)
        painter.drawRect(bib_rect)

        if bib_num == "2":
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(AJ_CANVAS, max(1.2, 1.8 * scale)))
            painter.drawRect(bib_rect.adjusted(2.5 * scale, 2.5 * scale, -2.5 * scale, -2.5 * scale))

        painter.setPen(QPen(AJ_INK, max(1.5, 2.2 * scale)))
        painter.drawLine(QPointF(bib_rect.right(), rect.top()), QPointF(bib_rect.right(), rect.bottom()))

        painter.setFont(fonts["bib"])
        painter.setPen(_bib_text_color(bib_num, rgb))
        painter.drawText(bib_rect, Qt.AlignmentFlag.AlignCenter, bib_num)

        # Optional shared training-ground chip neatly aligned on right
        right_cursor = rect.right() - 8.0 * scale
        t_info = self.config.get("player_team_data", {}).get(p_id, {})
        is_shared = bool(t_info.get("is_shared", False))
        abbr = (t_info.get("team_abbr") or "").strip()[:3]

        if is_shared and abbr:
            tg_key = t_info.get("team_name") or t_info.get("team_abbr")
            chip_accent = self._alliance_color_map().get(tg_key, AJ_PRIMARY)
            fm_chip = QFontMetrics(fonts["chip"])
            chip_w = fm_chip.horizontalAdvance(abbr) * 1.06 + 14.0 * scale
            chip_h = 28.0 * scale
            chip_rect = QRectF(right_cursor - chip_w, rect.center().y() - chip_h * 0.5, chip_w, chip_h)
            painter.setBrush(AJ_SOFT)
            painter.setPen(QPen(chip_accent, max(1.6, 2.2 * scale)))
            painter.drawRoundedRect(chip_rect, max(2.0, 3.0 * scale), max(2.0, 3.0 * scale))
            painter.setFont(fonts["chip"])
            painter.setPen(AJ_INK)
            painter.drawText(chip_rect, Qt.AlignmentFlag.AlignCenter, abbr)
            right_cursor = chip_rect.left() - 7.0 * scale
        else:
            right_cursor = rect.right() - 10.0 * scale

        label = name if name else f"{bib_num}번"
        name_x = bib_rect.right() + 10.0 * scale
        name_w = max(20.0 * scale, right_cursor - name_x)
        name_rect = QRectF(name_x, rect.top(), name_w, rect.height())
        fm_name = QFontMetrics(fonts["name"])
        if fm_name.horizontalAdvance(label) > name_w:
            draw_label = fm_name.elidedText(label, Qt.TextElideMode.ElideRight, int(name_w))
        else:
            draw_label = label
        painter.setFont(fonts["name"])
        painter.setPen(AJ_INK)
        painter.drawText(name_rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, draw_label)

    def _draw_tag_content_b(self, painter, p_id, bib_num, rgb, rider_color, name, rect: QRectF, fonts, scale: float):
        team_info = self.config.get("player_team_data", {}).get(
            p_id, {"team_shape": "circle", "team_abbr": "개인", "is_shared": False}
        )
        is_shared = bool(team_info.get("is_shared", False))
        shape = team_info.get("team_shape", "circle")
        abbr = (team_info.get("team_abbr") or "개인").strip()[:3]

        s = 38.0 * scale
        bx = rect.left() + 8.0 * scale
        by = rect.top() + (rect.height() - s) * 0.5
        cx, cy = bx + s * 0.5, by + s * 0.5

        if is_shared:
            tg_key = team_info.get("team_name") or team_info.get("team_abbr")
            chip_accent = self._alliance_color_map().get(tg_key, AJ_PRIMARY)
            painter.setBrush(AJ_SOFT)
            painter.setPen(QPen(chip_accent, max(1.8, 2.4 * scale), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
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

        label = name if name else f"{bib_num}번"
        name_x = bib_rect.right() + 10.0 * scale
        name_w = max(20.0 * scale, rect.right() - 10.0 * scale - name_x)
        name_rect = QRectF(name_x, rect.top(), name_w, rect.height())
        fm_name = QFontMetrics(fonts["name"])
        if fm_name.horizontalAdvance(label) > name_w:
            draw_label = fm_name.elidedText(label, Qt.TextElideMode.ElideRight, int(name_w))
        else:
            draw_label = label
        painter.setFont(fonts["name"])
        painter.setPen(AJ_INK)
        painter.drawText(name_rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, draw_label)

    # ------------------------------------------------------------------
    # Off-Track HUD: Flat Al Jazeera TV Lower-Third Focus Card (Title Safe 5%)
    # ------------------------------------------------------------------
    def _draw_focus_card(self, painter, video_rect: QRectF, focused_num: str, fonts: dict, scale: float):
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

        rgb = KEIRIN_COLORS.get(focused_num, (250, 144, 0))
        card_w = min(video_rect.width() * 0.90, 440.0 * scale)
        card_h = 104.0 * scale
        bottom_margin = max(20.0, video_rect.height() * 0.05)

        rect = QRectF(
            video_rect.left() + (video_rect.width() - card_w) * 0.5,
            video_rect.bottom() - card_h - bottom_margin,
            card_w,
            card_h,
        )

        radius = max(3.0, 5.0 * scale)
        border_w = max(2.2, 3.0 * scale)
        self._draw_broadcast_card(painter, rect, radius, AJ_INK, border_w)

        stripe_w = max(5.0, 8.0 * scale)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(AJ_PRIMARY)
        painter.drawRect(QRectF(rect.left() + border_w * 0.5, rect.top() + border_w * 0.5, stripe_w, rect.height() - border_w))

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

        info_x = badge_rect.right() + 16.0 * scale
        info_w = max(40.0 * scale, rect.right() - 16.0 * scale - info_x)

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

        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(AJ_INK, border_w))
        painter.drawRoundedRect(rect, radius, radius)

    # ------------------------------------------------------------------
    # Shared Flat Opaque Broadcast Card Primitive (Zero Drop Shadow)
    # ------------------------------------------------------------------
    def _draw_broadcast_card(self, painter, rect: QRectF, radius: float, border_color: QColor, border_w: float):
        painter.setBrush(AJ_CANVAS)
        painter.setPen(QPen(border_color, border_w))
        painter.drawRoundedRect(rect, radius, radius)

    # ------------------------------------------------------------------
    # Preview-ONLY Operator Diagnostic Overlays (NEVER exposed on-air)
    # ------------------------------------------------------------------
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
        ax = video_rect.width() * 0.035
        ay = video_rect.height() * 0.035
        action_rect = video_rect.adjusted(ax, ay, -ax, -ay)
        pen_a = QPen(QColor(56, 189, 248, 140), 1.2, Qt.PenStyle.DashLine)
        pen_a.setCosmetic(True)
        painter.setPen(pen_a)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(action_rect)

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
