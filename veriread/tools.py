"""Multi-turn visual inspection & ReFocus-style scratchpad tools for OCR RL."""
from __future__ import annotations

import base64
import io
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps

# Allow high-resolution 8K+ archival/benchmark scans while keeping a finite ceiling against decompression bombs
Image.MAX_IMAGE_PIXELS = max(getattr(Image, "MAX_IMAGE_PIXELS", 0) or 0, 200_000_000)

from .transforms import ImageTransform, transform_image

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "crop_zoom",
            "description": (
                "Crop and zoom into a rectangular region of the current oriented full view (preserving prior rotate_view/flip_view until reset_view) "
                "to inspect small, blurry, or dense text. Coordinates are normalized [0, 1000] (x0, y0 = top-left; x1, y1 = bottom-right)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "x0": {"type": "number", "description": "Left edge in [0, 1000]"},
                    "y0": {"type": "number", "description": "Top edge in [0, 1000]"},
                    "x1": {"type": "number", "description": "Right edge in [0, 1000]"},
                    "y1": {"type": "number", "description": "Bottom edge in [0, 1000]"},
                    "scale": {"type": "number", "description": "Optional upscaling factor (1.0..4.0, default 2.0)"},
                },
                "required": ["x0", "y0", "x1", "y1"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rotate_view",
            "description": "Rotate the current view clockwise by angle_deg (e.g. 90, 180, 270, or small tilt angle) to read rotated or upside-down text.",
            "parameters": {
                "type": "object",
                "properties": {
                    "angle_deg": {"type": "number", "description": "Clockwise rotation in degrees (-180..360)"},
                },
                "required": ["angle_deg"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "flip_view",
            "description": "Flip (mirror) the current view horizontally or vertically to read mirrored/reflected text.",
            "parameters": {
                "type": "object",
                "properties": {
                    "direction": {
                        "type": "string",
                        "enum": ["horizontal", "vertical"],
                        "description": "Mirror axis: 'horizontal' (left-right) or 'vertical' (top-bottom).",
                    },
                },
                "required": ["direction"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "enhance_view",
            "description": (
                "Adjust contrast, sharpness, or invert colors on a region of the current oriented view (or current crop) "
                "to read low-contrast, backlit, or faded text."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "contrast": {"type": "number", "description": "Contrast multiplier (0.5..3.0, default 1.6)"},
                    "sharpness": {"type": "number", "description": "Sharpness multiplier (0.5..3.0, default 1.8)"},
                    "invert": {"type": "boolean", "description": "Invert colors if true (useful for dark backlit LEDs)"},
                    "x0": {"type": "number", "description": "Optional crop left in [0, 1000]"},
                    "y0": {"type": "number", "description": "Optional crop top in [0, 1000]"},
                    "x1": {"type": "number", "description": "Optional crop right in [0, 1000]"},
                    "y1": {"type": "number", "description": "Optional crop bottom in [0, 1000]"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grid_overlay",
            "description": "Overlay a labeled coordinate grid (0..1000) on the current oriented view to help measure exact bounding boxes or polygons.",
            "parameters": {
                "type": "object",
                "properties": {
                    "step": {"type": "integer", "description": "Grid spacing in [0, 1000] units (default 100)"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "highlight_box",
            "description": (
                "Visual scratchpad: draw an attention box around a region [x0, y0, x1, y1] (0..1000) with optional label "
                "to mark evidence, track read regions, or check alignment."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "x0": {"type": "number", "description": "Left edge in [0, 1000]"},
                    "y0": {"type": "number", "description": "Top edge in [0, 1000]"},
                    "x1": {"type": "number", "description": "Right edge in [0, 1000]"},
                    "y1": {"type": "number", "description": "Bottom edge in [0, 1000]"},
                    "color": {"type": "string", "description": "Outline color (red, green, blue, yellow, cyan, magenta; default red)"},
                    "label": {"type": "string", "description": "Optional short label to render at top-left of the box"},
                    "reset": {"type": "boolean", "description": "If true, clear prior scratchpad drawings first (default false)"},
                },
                "required": ["x0", "y0", "x1", "y1"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "draw_ruler",
            "description": (
                "Visual scratchpad: draw a horizontal or vertical alignment ruler across the image at normalized position `pos` in [0, 1000] "
                "(useful for tracing table rows/columns or checking spatial alignment)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "orientation": {
                        "type": "string",
                        "enum": ["horizontal", "vertical"],
                        "description": "Ruler orientation ('horizontal' at y=pos, or 'vertical' at x=pos).",
                    },
                    "pos": {"type": "number", "description": "Position in [0, 1000] along the perpendicular axis"},
                    "color": {"type": "string", "description": "Line color (cyan, red, yellow, green, magenta; default cyan)"},
                    "reset": {"type": "boolean", "description": "If true, clear prior scratchpad drawings first (default false)"},
                },
                "required": ["orientation", "pos"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "mask_region",
            "description": (
                "Visual scratchpad: dim, blur, or mask out a region [x0, y0, x1, y1] (0..1000) to suppress distracting text "
                "or mark already-transcribed areas."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "x0": {"type": "number", "description": "Left edge in [0, 1000]"},
                    "y0": {"type": "number", "description": "Top edge in [0, 1000]"},
                    "x1": {"type": "number", "description": "Right edge in [0, 1000]"},
                    "y1": {"type": "number", "description": "Bottom edge in [0, 1000]"},
                    "mode": {"type": "string", "enum": ["dim", "blur", "solid"], "description": "Masking style (default dim)"},
                    "reset": {"type": "boolean", "description": "If true, clear prior scratchpad drawings first (default false)"},
                },
                "required": ["x0", "y0", "x1", "y1"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "reset_view",
            "description": "Reset the view and visual scratchpad back to the original episode image.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]

TOOL_SYSTEM_PROMPT = (
    "You have access to visual inspection and scratchpad tools (all coordinates in [0, 1000]): "
    "`crop_zoom(x0, y0, x1, y1, scale=2.0)`, `rotate_view(angle_deg)`, `flip_view(direction)`, "
    "`enhance_view(contrast=1.6, sharpness=1.8, invert=false, ...)`, `grid_overlay(step=100)`, "
    "`highlight_box(x0, y0, x1, y1, color='red', label='')`, `draw_ruler(orientation, pos, color='cyan')`, "
    "`mask_region(x0, y0, x1, y1, mode='dim')`, and `reset_view()`. "
    "Use them whenever text is tiny, blurry, rotated, mirrored, low-contrast, tabular, or dense. "
    "You may invoke tools via native tool calls OR by emitting `<tool_call>{\"name\": \"crop_zoom\", \"arguments\": {...}}</tool_call>`. "
    "When ready, output ONLY your final answer with no tool call tags."
)

_NAMED_COLORS: dict[str, tuple[int, int, int]] = {
    "red": (235, 50, 50),
    "green": (40, 200, 70),
    "blue": (50, 120, 255),
    "yellow": (250, 220, 40),
    "cyan": (40, 225, 240),
    "magenta": (235, 60, 220),
    "orange": (250, 145, 30),
    "white": (245, 245, 245),
    "black": (20, 20, 20),
}


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]
    call_id: str | None = None


@dataclass
class ToolCallRecord:
    """Structured telemetry for one executed tool call (used by grounded tool reward)."""
    name: str
    arguments: dict[str, Any]
    ok: bool
    box_norm100: tuple[float, float, float, float] | None = None
    is_duplicate: bool = False
    turn: int = 0


@dataclass
class ToolResult:
    ok: bool
    message: str
    image_data_url: str | None = None
    image_size: tuple[int, int] | None = None
    record: ToolCallRecord | None = None


_XML_TOOL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def _coerce_tool_args(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, str):
        try:
            raw_args = json.loads(raw_args)
        except Exception:
            return {}
    if isinstance(raw_args, dict):
        return dict(raw_args)
    return {}


def parse_tool_calls(action: str | dict[str, Any]) -> list[ToolCall]:
    """Parse tool calls from either an OpenAI/OpenRouter assistant message dict or raw text containing <tool_call> JSON."""
    calls: list[ToolCall] = []
    if isinstance(action, dict):
        if "name" in action and "arguments" in action:
            return [ToolCall(name=str(action["name"]), arguments=_coerce_tool_args(action["arguments"]), call_id=action.get("id"))]
        for tc in action.get("tool_calls") or []:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") or {}
            if not isinstance(fn, dict):
                continue
            if fn.get("name"):
                calls.append(ToolCall(name=str(fn["name"]), arguments=_coerce_tool_args(fn.get("arguments")), call_id=tc.get("id")))
        if calls:
            return calls
        text = str(action.get("content") or "")
    else:
        text = str(action or "")

    for m in _XML_TOOL_RE.finditer(text):
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict) and obj.get("name"):
                calls.append(ToolCall(name=str(obj["name"]), arguments=_coerce_tool_args(obj.get("arguments"))))
        except Exception:
            continue
    return calls


def encode_pil_data_url(im: Image.Image, max_side: int = 1600, fmt: str = "PNG") -> str:
    work = im.convert("RGB")
    if max(work.size) > max_side:
        work.thumbnail((max_side, max_side), Image.LANCZOS)
    buf = io.BytesIO()
    if fmt.upper() == "JPEG":
        work.save(buf, format="JPEG", quality=92)
        mime = "image/jpeg"
    else:
        work.save(buf, format="PNG", compress_level=1)
        mime = "image/png"
    return f"data:{mime};base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"


def compose_orient_mat(
    left: tuple[float, float, float, float],
    right: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    """Compose 2x2 orthogonal matrices `left @ right` acting on centered [0, 100] image coordinates."""
    l00, l01, l10, l11 = left
    r00, r01, r10, r11 = right
    return (
        l00 * r00 + l01 * r10,
        l00 * r01 + l01 * r11,
        l10 * r00 + l11 * r10,
        l10 * r01 + l11 * r11,
    )


def rot_orient_mat(angle_deg: float) -> tuple[float, float, float, float]:
    """2x2 matrix for clockwise rotation by `angle_deg` in y-down image coordinates."""
    import math

    a = float(angle_deg) % 360.0
    if abs(a) < 1e-6 or abs(a - 360.0) < 1e-6:
        return (1.0, 0.0, 0.0, 1.0)
    if abs(a - 90.0) < 1e-6:
        return (0.0, -1.0, 1.0, 0.0)
    if abs(a - 180.0) < 1e-6:
        return (-1.0, 0.0, 0.0, -1.0)
    if abs(a - 270.0) < 1e-6:
        return (0.0, 1.0, -1.0, 0.0)
    rad = math.radians(a)
    c, s = math.cos(rad), math.sin(rad)
    return (c, -s, s, c)


def flip_orient_mat(direction: str) -> tuple[float, float, float, float]:
    """2x2 matrix for horizontal or vertical reflection in y-down image coordinates."""
    if direction == "vertical":
        return (1.0, 0.0, 0.0, -1.0)
    return (-1.0, 0.0, 0.0, 1.0)


def _apply_orient_matrix_to_image(
    orig: Image.Image,
    mat: tuple[float, float, float, float],
) -> Image.Image:
    """Render `orig` under 2x2 orthogonal transform `mat` in a single pass (zero compounding padding or blur)."""
    import math

    m00, m01, m10, m11 = mat
    det = m00 * m11 - m01 * m10
    if det >= 0.0:
        work = orig
        deg = math.degrees(math.atan2(m10, m00)) % 360.0
    else:
        deg = math.degrees(math.atan2(-m10, -m00)) % 360.0
        if abs(deg - 180.0) < 1e-4:
            return ImageOps.flip(orig)
        work = ImageOps.mirror(orig)

    if deg < 1e-4 or (360.0 - deg) < 1e-4:
        return work
    if abs(deg - 90.0) < 1e-4:
        return work.rotate(-90, expand=True)
    if abs(deg - 180.0) < 1e-4:
        return work.rotate(180, expand=True)
    if abs(deg - 270.0) < 1e-4:
        return work.rotate(90, expand=True)
    return work.rotate(-deg, expand=True, resample=Image.BICUBIC)


class VisualToolExecutor:
    """Executes deterministic PIL-based visual inspection and scratchpad tools on an episode's image."""

    def __init__(
        self,
        image_path: str | Path,
        image_transform: ImageTransform | None = None,
        max_orig_side: int | None = None,
    ):
        self.image_path = Path(image_path)
        self.image_transform = image_transform
        raw = Image.open(self.image_path).convert("RGB")
        if max_orig_side and max(raw.size) > max_orig_side:
            raw.thumbnail((max_orig_side, max_orig_side), Image.LANCZOS)
        self._orig = transform_image(raw, image_transform)
        self._oriented_base = self._orig
        self._current = self._orig
        self._is_subview: bool = False
        self._canvas: Image.Image | None = None
        self._orient_mat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 1.0)
        self._seen_signatures: set[str] = set()
        self.history: list[ToolCallRecord] = []

    def _get_canvas(self, reset: bool = False) -> Image.Image:
        if reset or self._canvas is None:
            self._canvas = self._oriented_base.copy()
        return self._canvas

    def _state_key(self) -> tuple[float, float, float, float]:
        m00, m01, m10, m11 = self._orient_mat
        return (round(m00, 3), round(m01, 3), round(m10, 3), round(m11, 3))

    @property
    def orig_image(self) -> Image.Image:
        return self._orig

    @property
    def orig_size(self) -> tuple[int, int]:
        return self._orig.size

    def _norm_box_to_px_and_norm100(
        self, x0: float, y0: float, x1: float, y1: float, im: Image.Image | None = None
    ) -> tuple[tuple[int, int, int, int], tuple[float, float, float, float]]:
        import math
        if not all(math.isfinite(v) for v in (x0, y0, x1, y1)):
            raise ValueError(f"Non-finite box coordinates: {(x0, y0, x1, y1)}")
        target = im or self._oriented_base
        W, H = target.size
        # Tool schemas always define normalized coordinates on the [0, 1000] grid
        nx0, ny0 = max(0.0, min(100.0, x0 / 10.0)), max(0.0, min(100.0, y0 / 10.0))
        nx1, ny1 = max(0.0, min(100.0, x1 / 10.0)), max(0.0, min(100.0, y1 / 10.0))
        if nx1 < nx0:
            nx0, nx1 = nx1, nx0
        if ny1 < ny0:
            ny0, ny1 = ny1, ny0
        px0 = max(0, min(W - 1, int(round(nx0 * W / 100.0))))
        py0 = max(0, min(H - 1, int(round(ny0 * H / 100.0))))
        px1 = max(px0 + 4, min(W, int(round(nx1 * W / 100.0))))
        py1 = max(py0 + 4, min(H, int(round(ny1 * H / 100.0))))
        return (px0, py0, px1, py1), (nx0, ny0, nx1, ny1)

    def _color_rgb(self, name: Any, default: str = "red") -> tuple[int, int, int]:
        if isinstance(name, str):
            low = name.strip().lower()
            if low in _NAMED_COLORS:
                return _NAMED_COLORS[low]
            if re.match(r"^#[0-9a-f]{6}$", low):
                return (int(low[1:3], 16), int(low[3:5], 16), int(low[5:7], 16))
        return _NAMED_COLORS[default]

    def _record(
        self,
        name: str,
        args: dict[str, Any],
        ok: bool,
        turn: int,
        box_norm100: tuple[float, float, float, float] | None = None,
        state_before: tuple[float, float, float, float] | None = None,
    ) -> ToolCallRecord:
        st = state_before if state_before is not None else self._state_key()
        sig = json.dumps({"n": name, "a": args, "s": st}, sort_keys=True, default=str)
        is_dup = sig in self._seen_signatures
        self._seen_signatures.add(sig)
        rec = ToolCallRecord(
            name=name,
            arguments=dict(args),
            ok=ok,
            box_norm100=box_norm100,
            is_duplicate=is_dup,
            turn=turn,
        )
        self.history.append(rec)
        return rec

    def execute(self, call: ToolCall, turn: int = 0, encode_data_url: bool = True) -> ToolResult:
        name = call.name.strip()
        args = call.arguments if isinstance(call.arguments, dict) else {}
        state_before = self._state_key()
        def _enc(im: Image.Image) -> str | None:
            return encode_pil_data_url(im) if encode_data_url else None

        try:
            if name == "crop_zoom":
                (px0, py0, px1, py1), nbox = self._norm_box_to_px_and_norm100(
                    float(args["x0"]), float(args["y0"]), float(args["x1"]), float(args["y1"]), im=self._oriented_base
                )
                scale = max(1.0, min(4.0, float(args.get("scale", 2.0))))
                crop = self._oriented_base.crop((px0, py0, px1, py1))
                # Uniform scaling to preserve exact aspect ratio (never clamp width and height independently)
                eff_scale = scale
                max_dim = max(crop.width, crop.height)
                if max_dim * eff_scale > 1600.0:
                    eff_scale = 1600.0 / float(max_dim)
                nw = max(1, int(round(crop.width * eff_scale)))
                nh = max(1, int(round(crop.height * eff_scale)))
                zoomed = crop.resize((nw, nh), Image.LANCZOS)
                self._current = zoomed
                self._is_subview = True
                b1000 = [int(round(v * 10.0)) for v in nbox]
                rec = self._record(name, args, True, turn, box_norm100=nbox, state_before=state_before)
                return ToolResult(
                    ok=True,
                    message=(
                        f"Cropped [{b1000[0]},{b1000[1]},{b1000[2]},{b1000[3]}] (0..1000 frame) and zoomed to {nw}x{nh} px. "
                        "Report final coordinates in the ORIGINAL full-image frame."
                    ),
                    image_data_url=_enc(zoomed),
                    image_size=(nw, nh),
                    record=rec,
                )

            if name == "rotate_view":
                import math
                angle = float(args.get("angle_deg", 90.0))
                if not math.isfinite(angle):
                    raise ValueError(f"Non-finite angle_deg: {angle}")
                self._orient_mat = compose_orient_mat(rot_orient_mat(angle), self._orient_mat)
                self._oriented_base = _apply_orient_matrix_to_image(self._orig, self._orient_mat)
                if self._is_subview:
                    rot = self._current.rotate(-angle, expand=True, resample=Image.BICUBIC)
                else:
                    rot = self._oriented_base
                self._current = rot
                self._canvas = None
                rec = self._record(name, args, True, turn, state_before=state_before)
                return ToolResult(
                    ok=True,
                    message=f"Rotated view clockwise by {angle:.1f} deg ({rot.width}x{rot.height}). Report final coordinates in the ORIGINAL image frame.",
                    image_data_url=_enc(rot),
                    image_size=rot.size,
                    record=rec,
                )

            if name == "flip_view":
                direction = str(args.get("direction", "horizontal")).strip().lower()
                if direction != "vertical":
                    direction = "horizontal"
                self._orient_mat = compose_orient_mat(flip_orient_mat(direction), self._orient_mat)
                self._oriented_base = _apply_orient_matrix_to_image(self._orig, self._orient_mat)
                if self._is_subview:
                    flipped = ImageOps.flip(self._current) if direction == "vertical" else ImageOps.mirror(self._current)
                else:
                    flipped = self._oriented_base
                self._current = flipped
                self._canvas = None
                rec = self._record(name, {"direction": direction}, True, turn, state_before=state_before)
                return ToolResult(
                    ok=True,
                    message=f"Flipped view {direction}ly ({flipped.width}x{flipped.height}).",
                    image_data_url=_enc(flipped),
                    image_size=flipped.size,
                    record=rec,
                )

            if name == "enhance_view":
                nbox = None
                if all(k in args for k in ("x0", "y0", "x1", "y1")):
                    (px0, py0, px1, py1), nbox = self._norm_box_to_px_and_norm100(
                        float(args["x0"]), float(args["y0"]), float(args["x1"]), float(args["y1"]), im=self._oriented_base
                    )
                    im = self._oriented_base.crop((px0, py0, px1, py1))
                    self._is_subview = True
                else:
                    im = self._current.copy()
                contrast = max(0.5, min(3.0, float(args.get("contrast", 1.6))))
                sharpness = max(0.5, min(3.0, float(args.get("sharpness", 1.8))))
                im = ImageEnhance.Contrast(im).enhance(contrast)
                im = ImageEnhance.Sharpness(im).enhance(sharpness)
                if bool(args.get("invert", False)):
                    im = ImageOps.invert(im)
                self._current = im
                rec = self._record(name, args, True, turn, box_norm100=nbox, state_before=state_before)
                return ToolResult(
                    ok=True,
                    message=f"Enhanced view (contrast={contrast}, sharpness={sharpness}, invert={bool(args.get('invert', False))}).",
                    image_data_url=_enc(im),
                    image_size=im.size,
                    record=rec,
                )

            if name == "grid_overlay":
                step = max(50, min(500, int(args.get("step", 100))))
                im = self._oriented_base.copy()
                if max(im.size) > 1400:
                    im.thumbnail((1400, 1400), Image.LANCZOS)
                W, H = im.size
                dr = ImageDraw.Draw(im)
                for g in range(step, 1000, step):
                    x = int(round(g * W / 1000.0))
                    y = int(round(g * H / 1000.0))
                    dr.line([(x, 0), (x, H)], fill=(255, 80, 80), width=1)
                    dr.line([(0, y), (W, y)], fill=(255, 80, 80), width=1)
                    dr.text((x + 2, 2), str(g), fill=(255, 255, 0))
                    dr.text((2, y + 2), str(g), fill=(255, 255, 0))
                self._current = im
                self._is_subview = False
                rec = self._record(name, {"step": step}, True, turn, state_before=state_before)
                return ToolResult(
                    ok=True,
                    message=f"Overlaid 0..1000 coordinate grid (step={step}).",
                    image_data_url=_enc(im),
                    image_size=im.size,
                    record=rec,
                )

            if name == "highlight_box":
                canvas = self._get_canvas(reset=bool(args.get("reset", False)))
                (px0, py0, px1, py1), nbox = self._norm_box_to_px_and_norm100(
                    float(args["x0"]), float(args["y0"]), float(args["x1"]), float(args["y1"]), im=canvas
                )
                rgb = self._color_rgb(args.get("color"), default="red")
                label = str(args.get("label") or "").strip()[:32]
                overlay = canvas.convert("RGBA")
                draw = ImageDraw.Draw(overlay, "RGBA")
                draw.rectangle([px0, py0, px1, py1], fill=(rgb[0], rgb[1], rgb[2], 38), outline=(rgb[0], rgb[1], rgb[2], 235), width=3)
                if label:
                    draw.rectangle([px0, max(0, py0 - 16), min(overlay.width, px0 + 8 * len(label) + 8), py0], fill=(rgb[0], rgb[1], rgb[2], 220))
                    draw.text((px0 + 3, max(0, py0 - 14)), label, fill=(255, 255, 255, 255))
                self._canvas = overlay.convert("RGB")
                self._current = self._canvas
                self._is_subview = False
                b1000 = [int(round(v * 10.0)) for v in nbox]
                rec = self._record(name, args, True, turn, box_norm100=nbox, state_before=state_before)
                return ToolResult(
                    ok=True,
                    message=f"Highlighted box [{b1000[0]},{b1000[1]},{b1000[2]},{b1000[3]}] (0..1000 frame) on scratchpad.",
                    image_data_url=_enc(self._canvas),
                    image_size=self._canvas.size,
                    record=rec,
                )

            if name == "draw_ruler":
                import math
                canvas = self._get_canvas(reset=bool(args.get("reset", False)))
                orient = str(args.get("orientation", "horizontal")).strip().lower()
                raw_pos = float(args.get("pos", 500.0))
                if not math.isfinite(raw_pos):
                    raise ValueError(f"Non-finite pos: {raw_pos}")
                pos = max(0.0, min(1000.0, raw_pos))
                scale = 100.0 if pos <= 100.0 and args.get("scale") == 100 else 1000.0
                rgb = self._color_rgb(args.get("color"), default="cyan")
                W, H = canvas.size
                dr = ImageDraw.Draw(canvas)
                if orient == "vertical":
                    x = max(0, min(W - 1, int(round(pos * W / scale))))
                    dr.line([(x, 0), (x, H)], fill=rgb, width=2)
                    dr.text((min(W - 30, x + 4), 4), f"x={int(round(pos))}", fill=rgb)
                else:
                    orient = "horizontal"
                    y = max(0, min(H - 1, int(round(pos * H / scale))))
                    dr.line([(0, y), (W, y)], fill=rgb, width=2)
                    dr.text((4, min(H - 16, y + 4)), f"y={int(round(pos))}", fill=rgb)
                self._canvas = canvas
                self._current = canvas
                self._is_subview = False
                rec = self._record(name, {"orientation": orient, "pos": pos}, True, turn, state_before=state_before)
                return ToolResult(
                    ok=True,
                    message=f"Drew {orient} alignment ruler at {pos:.1f}.",
                    image_data_url=_enc(canvas),
                    image_size=canvas.size,
                    record=rec,
                )

            if name == "mask_region":
                canvas = self._get_canvas(reset=bool(args.get("reset", False)))
                (px0, py0, px1, py1), nbox = self._norm_box_to_px_and_norm100(
                    float(args["x0"]), float(args["y0"]), float(args["x1"]), float(args["y1"]), im=canvas
                )
                mode = str(args.get("mode", "dim")).strip().lower()
                region = canvas.crop((px0, py0, px1, py1))
                if mode == "blur":
                    region = region.filter(ImageFilter.GaussianBlur(radius=8))
                elif mode == "solid":
                    region = Image.new("RGB", region.size, (32, 32, 32))
                else:
                    mode = "dim"
                    region = ImageEnhance.Brightness(region).enhance(0.28)
                canvas.paste(region, (px0, py0))
                self._canvas = canvas
                self._current = canvas
                self._is_subview = False
                b1000 = [int(round(v * 10.0)) for v in nbox]
                rec = self._record(name, args, True, turn, box_norm100=nbox, state_before=state_before)
                return ToolResult(
                    ok=True,
                    message=f"Masked region [{b1000[0]},{b1000[1]},{b1000[2]},{b1000[3]}] (0..1000 frame, mode={mode}).",
                    image_data_url=_enc(canvas),
                    image_size=canvas.size,
                    record=rec,
                )

            if name == "reset_view":
                self._oriented_base = self._orig
                self._current = self._orig
                self._is_subview = False
                self._canvas = None
                self._orient_mat = (1.0, 0.0, 0.0, 1.0)
                rec = self._record(name, {}, True, turn, state_before=state_before)
                return ToolResult(
                    ok=True,
                    message="Reset view and visual scratchpad to the initial image.",
                    image_data_url=_enc(self._orig),
                    image_size=self._orig.size,
                    record=rec,
                )

            rec = self._record(name, args, False, turn, state_before=state_before)
            return ToolResult(
                ok=False,
                message=(
                    f"Unknown tool '{name}'. Available: crop_zoom, rotate_view, flip_view, enhance_view, "
                    "grid_overlay, highlight_box, draw_ruler, mask_region, reset_view."
                ),
                record=rec,
            )
        except Exception as e:
            rec = self._record(name, args, False, turn, state_before=state_before)
            return ToolResult(ok=False, message=f"Tool '{name}' failed: {e}", record=rec)
