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


def polygon_iou(poly_a: list[Point] | None, poly_b: list[Point] | None) -> float:
    """Exact convex polygon IoU with automatic fallback to AABB IoU if degenerate."""
    if not poly_a or not poly_b or len(poly_a) < 3 or len(poly_b) < 3:
        return bbox_iou(polygon_to_bbox(poly_a), polygon_to_bbox(poly_b))
    pts_a = [(p.x, p.y) for p in poly_a]
    pts_b = [(p.x, p.y) for p in poly_b]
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
