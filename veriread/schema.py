"""Canonical OCR RL Pydantic v2 schema (synced with visheratin/ocr-rl-data)."""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Literal

from PIL import Image, ImageDraw
from pydantic import BaseModel, ConfigDict, Field, model_validator


class Point(BaseModel):
    x: float
    y: float


class TextStyle(BaseModel):
    model_config = ConfigDict(extra="allow")

    font_family: str | None = None
    font_description: str | None = None
    font_weight: Literal["100", "200", "300", "400", "500", "600", "700", "800", "900"] | None = None
    font_style: Literal["normal", "italic", "oblique"] | None = None
    text_case: Literal["lowercase", "uppercase", "title", "sentence", "mixed"] | None = None
    text_orientation: Literal["horizontal", "vertical"] | None = None
    text_alignment: Literal["left", "center", "right", "justify"] | None = None
    text_decoration: Literal["none", "underline", "line-through", "overline", "outline", "shadow"] | None = None
    background_color: str | None = None
    rotation: float | None = Field(None, ge=-180, le=180)


class TextLine(BaseModel):
    text: str
    colors: list[str] | None = Field(
        None,
        description="list of hex colors (e.g. #RRGGBB), fill when lines have different colors, otherwise None",
    )
    polygon: list[Point] | None = None
    illegible: bool | None = None


class Text(BaseModel):
    description: str | None = None
    type: Literal[
        "paragraph", "heading", "list_item", "table_cell",
        "caption", "sign", "label", "code", "formula", "kv_pair"
    ] | None = None
    language: str | None = Field(
        None, pattern=r"^[A-Za-z]{2,3}(-[A-Za-z]{4})?(-[A-Za-z]{2}|\d{3})?$"
    )
    script: str | None = Field(None, pattern=r"^[A-Z][a-z]{3}$")
    colors: list[str] | None = Field(
        None,
        description="list of hex colors (e.g. #RRGGBB), fill if all lines in the text have the same color, otherwise None",
    )
    lines: list[TextLine]
    style: TextStyle | None = None

    @model_validator(mode="after")
    def _enforce_colors_invariant(self) -> "Text":
        self.colors = _clean_hex_list(self.colors)
        for ln in self.lines:
            ln.colors = _clean_hex_list(ln.colors)
        if not self.lines:
            return self
        line_color_tuples = [tuple(ln.colors) if ln.colors else None for ln in self.lines]
        non_null = [t for t in line_color_tuples if t is not None]
        if not non_null:
            return self
        if self.colors is not None:
            parent_t = tuple(self.colors)
            if all(t == parent_t for t in non_null):
                for ln in self.lines:
                    ln.colors = None
                return self
            for ln in self.lines:
                if ln.colors is None:
                    ln.colors = list(self.colors)
            self.colors = None
            return self
        if all(t is not None for t in line_color_tuples) and len(set(line_color_tuples)) == 1:
            self.colors = list(line_color_tuples[0])  # type: ignore[arg-type]
            for ln in self.lines:
                ln.colors = None
        return self

    def effective_line_colors(self, line: TextLine) -> list[str]:
        return list(line.colors or self.colors or [])


class OCRAnnotation(BaseModel):
    objects: list[Text]
    no_text: bool | None = None
    structures: dict | None = None

    def all_lines(self, include_illegible_empty: bool = False) -> list[tuple[int, Text, TextLine]]:
        out: list[tuple[int, Text, TextLine]] = []
        for oi, obj in enumerate(self.objects):
            for ln in obj.lines:
                if not include_illegible_empty and ln.illegible and not (ln.text or "").strip():
                    continue
                out.append((oi, obj, ln))
        return out


class FrameOCR(BaseModel):
    timestamp_s: float
    frame_idx: int
    objects: list[Text]


class VideoOCRAnnotation(BaseModel):
    frames: list[FrameOCR]
    tracks: list[dict] | None = None


HEX_COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")


def _clean_hex_color(c: Any) -> str | None:
    if not isinstance(c, str):
        return None
    s = c.strip()
    if HEX_COLOR_RE.match(s):
        return s.upper()
    if len(s) == 6 and all(ch in "0123456789abcdefABCDEF" for ch in s):
        return f"#{s.upper()}"
    return None


def _clean_hex_list(raw: Any) -> list[str] | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, list):
        return None
    out: list[str] = []
    for item in raw:
        c = _clean_hex_color(item)
        if c and c not in out:
            out.append(c)
    return out if out else None


def polygon_to_bbox(poly: list[Point] | None) -> tuple[float, float, float, float] | None:
    if not poly:
        return None
    xs = [p.x for p in poly]
    ys = [p.y for p in poly]
    return (min(xs), min(ys), max(xs), max(ys))


def bbox_iou(a: tuple[float, float, float, float] | None, b: tuple[float, float, float, float] | None) -> float:
    if not a or not b:
        return 0.0
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(0.0, (b[2] - b[0]) * (b[3] - b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _poly_area(pts: list[tuple[float, float]]) -> float:
    n = len(pts)
    if n < 3:
        return 0.0
    s = 0.0
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return abs(s) * 0.5


def _ensure_ccw(pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if len(pts) < 3:
        return pts
    s = sum(pts[i][0] * pts[(i + 1) % len(pts)][1] - pts[(i + 1) % len(pts)][0] * pts[i][1] for i in range(len(pts)))
    return list(reversed(pts)) if s < 0 else list(pts)


def _sutherland_hodgman_clip(
    subject: list[tuple[float, float]],
    clip: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Exact 2D convex polygon intersection (pure Python, zero C dependencies)."""
    output = _ensure_ccw(subject)
    clip_ccw = _ensure_ccw(clip)
    if len(output) < 3 or len(clip_ccw) < 3:
        return []

    def inside(p, a, b):
        return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= -1e-9

    def intersect(p1, p2, a, b):
        dx1, dy1 = p2[0] - p1[0], p2[1] - p1[1]
        dx2, dy2 = b[0] - a[0], b[1] - a[1]
        denom = dx1 * dy2 - dy1 * dx2
        if abs(denom) < 1e-12:
            return p2
        t = ((a[0] - p1[0]) * dy2 - (a[1] - p1[1]) * dx2) / denom
        return (p1[0] + t * dx1, p1[1] + t * dy1)

    for i in range(len(clip_ccw)):
        a = clip_ccw[i]
        b = clip_ccw[(i + 1) % len(clip_ccw)]
        inp = output
        output = []
        if not inp:
            break
        s = inp[-1]
        for e in inp:
            if inside(e, a, b):
                if not inside(s, a, b):
                    output.append(intersect(s, e, a, b))
                output.append(e)
            elif inside(s, a, b):
                output.append(intersect(s, e, a, b))
            s = e
    return output


def _is_convex_polygon(pts: list[tuple[float, float]]) -> bool:
    """Return True iff `pts` forms a simple (winding-number 1), strictly/weakly convex polygon."""
    clean: list[tuple[float, float]] = []
    for p in pts:
        if not clean or abs(p[0] - clean[-1][0]) > 1e-9 or abs(p[1] - clean[-1][1]) > 1e-9:
            clean.append(p)
    if len(clean) >= 2 and abs(clean[0][0] - clean[-1][0]) <= 1e-9 and abs(clean[0][1] - clean[-1][1]) <= 1e-9:
        clean.pop()
    m = len(clean)
    if m < 3:
        return False
    sign = 0
    total_turn = 0.0
    for i in range(m):
        x0, y0 = clean[i]
        x1, y1 = clean[(i + 1) % m]
        x2, y2 = clean[(i + 2) % m]
        dx1, dy1 = x1 - x0, y1 - y0
        dx2, dy2 = x2 - x1, y2 - y1
        cross = dx1 * dy2 - dy1 * dx2
        dot = dx1 * dx2 + dy1 * dy2
        if abs(cross) > 1e-9:
            s = 1 if cross > 0 else -1
            if sign == 0:
                sign = s
            elif s != sign:
                return False
        elif dot <= 0.0:
            return False
        total_turn += math.atan2(cross, dot)
    return sign != 0 and abs(abs(total_turn) - 2.0 * math.pi) < 1e-3


def _scanline_polygon_iou(
    pts_a: list[tuple[float, float]],
    pts_b: list[tuple[float, float]],
    n_rows: int = 512,
) -> float:
    """Continuous-interval even-odd scanline IoU over the joint bounding box (handles concave & self-intersecting polygons)."""
    ax0, ax1 = min(x for x, _ in pts_a), max(x for x, _ in pts_a)
    ay0, ay1 = min(y for _, y in pts_a), max(y for _, y in pts_a)
    bx0, bx1 = min(x for x, _ in pts_b), max(x for x, _ in pts_b)
    by0, by1 = min(y for _, y in pts_b), max(y for _, y in pts_b)

    if ax1 - ax0 <= 1e-6 or ay1 - ay0 <= 1e-6 or bx1 - bx0 <= 1e-6 or by1 - by0 <= 1e-6:
        return bbox_iou((ax0, ay0, ax1, ay1), (bx0, by0, bx1, by1))
    if min(ax1, bx1) <= max(ax0, bx0) or min(ay1, by1) <= max(ay0, by0):
        return 0.0

    y_lo = min(ay0, by0)
    y_hi = max(ay1, by1)
    dy = (y_hi - y_lo) / float(n_rows)

    def _intervals_at(pts: list[tuple[float, float]], yc: float) -> list[tuple[float, float]]:
        xs: list[float] = []
        n = len(pts)
        for i in range(n):
            x1, y1 = pts[i]
            x2, y2 = pts[(i + 1) % n]
            if (y1 <= yc < y2) or (y2 <= yc < y1):
                t = (yc - y1) / (y2 - y1)
                xs.append(x1 + t * (x2 - x1))
        if len(xs) < 2:
            return []
        xs.sort()
        segs: list[tuple[float, float]] = []
        for k in range(0, len(xs) - 1, 2):
            s, e = xs[k], xs[k + 1]
            if e - s <= 1e-12:
                continue
            if segs and s <= segs[-1][1] + 1e-12:
                segs[-1] = (segs[-1][0], max(segs[-1][1], e))
            else:
                segs.append((s, e))
        return segs

    area_a = 0.0
    area_b = 0.0
    inter = 0.0
    for r in range(n_rows):
        yc = y_lo + (r + 0.5) * dy
        sa = _intervals_at(pts_a, yc) if ay0 <= yc <= ay1 else []
        sb = _intervals_at(pts_b, yc) if by0 <= yc <= by1 else []
        for s, e in sa:
            area_a += e - s
        for s, e in sb:
            area_b += e - s
        if sa and sb:
            i = j = 0
            while i < len(sa) and j < len(sb):
                lo = max(sa[i][0], sb[j][0])
                hi = min(sa[i][1], sb[j][1])
                if hi > lo:
                    inter += hi - lo
                if sa[i][1] < sb[j][1]:
                    i += 1
                else:
                    j += 1

    union = area_a + area_b - inter
    if union <= 1e-9:
        return bbox_iou((ax0, ay0, ax1, ay1), (bx0, by0, bx1, by1))
    return max(0.0, min(1.0, inter / union))


def polygon_iou(poly_a: list[Point] | None, poly_b: list[Point] | None) -> float:
    """Exact 2D polygon IoU (Sutherland-Hodgman for convex polygons, continuous scanline IoU for concave/non-simple, AABB fallback if degenerate)."""
    if not poly_a or not poly_b or len(poly_a) < 3 or len(poly_b) < 3:
        return bbox_iou(polygon_to_bbox(poly_a), polygon_to_bbox(poly_b))
    pts_a = [(p.x, p.y) for p in poly_a]
    pts_b = [(p.x, p.y) for p in poly_b]
    if not (_is_convex_polygon(pts_a) and _is_convex_polygon(pts_b)):
        return _scanline_polygon_iou(pts_a, pts_b)
    area_a = _poly_area(pts_a)
    area_b = _poly_area(pts_b)
    if area_a <= 1e-6 or area_b <= 1e-6:
        return bbox_iou(polygon_to_bbox(poly_a), polygon_to_bbox(poly_b))
    inter_pts = _sutherland_hodgman_clip(pts_a, pts_b)
    inter = _poly_area(inter_pts)
    union = area_a + area_b - inter
    return max(0.0, min(1.0, inter / union)) if union > 1e-9 else 0.0


def polygon_tilt_deg(poly: list[Point] | None) -> float:
    """Estimate top-edge tilt angle in degrees (0..90) for difficulty scoring."""
    if not poly or len(poly) < 2:
        return 0.0
    dx = poly[1].x - poly[0].x
    dy = poly[1].y - poly[0].y
    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        return 0.0
    ang = abs(math.degrees(math.atan2(dy, dx))) % 180.0
    return min(ang, 180.0 - ang)
