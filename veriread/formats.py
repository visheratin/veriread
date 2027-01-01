"""Multi-format OCR target renderers & parsers (plain text, Markdown, XML, canonical & dynamic JSON schemas)."""
from __future__ import annotations

import json
import random
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Any, Literal

from .schema import OCRAnnotation, Point, Text, TextLine, polygon_to_bbox

OutputFormat = Literal[
    "plain_text",
    "markdown",
    "xml_tagged",
    "json_lines",
    "json_blocks",
    "json_pixels",
    "json_dynamic",
    "json_schema_strict",
    "json_canonical",
    "vqa_short",
    "vqa_json",
]

CoordScale = Literal["norm100", "norm1000", "pixel"]

_BLOCK_TYPE_ENUM = [
    "paragraph", "heading", "list_item", "table_cell",
    "caption", "sign", "label", "code", "formula", "kv_pair",
]


@dataclass
class DynamicSchemaSpec:
    """Specifies a dynamically generated JSON schema variant so models learn general schema following."""
    root_key: str = "items"
    text_key: str = "text"
    box_key: str | None = "bbox"          # None = omit geometry
    box_kind: Literal["bbox", "polygon"] = "bbox"
    coord_scale: CoordScale = "norm1000"
    extra_fields: list[str] = field(default_factory=list)  # subset of ["type", "language", "script", "colors"]

    def prompt_description(
        self,
        img_size: tuple[int, int] | None = None,
        rng: random.Random | None = None,
        split: Literal["train", "eval", "all"] = "train",
    ) -> str:
        from .prompts import FORMAT_DYNAMIC_JSON_WRAPPERS, pick_prompt

        scale_desc = {
            "norm100": "normalized floats in [0.0, 100.0]",
            "norm1000": "integers normalized to [0, 1000]",
            "pixel": f"pixel coordinates (image {img_size[0]}x{img_size[1]})" if img_size else "pixel coordinates",
        }[self.coord_scale]
        fields = [f'"{self.text_key}": string']
        if self.box_key:
            if self.box_kind == "polygon":
                fields.append(f'"{self.box_key}": [[x0,y0],[x1,y1],[x2,y2],[x3,y3]] ({scale_desc})')
            else:
                fields.append(f'"{self.box_key}": [x0, y0, x1, y1] ({scale_desc})')
        for ef in self.extra_fields:
            if ef == "colors":
                fields.append('"colors": ["#RRGGBB", ...] | null')
            else:
                fields.append(f'"{ef}": string | null')
        schema_str = f'{{"{self.root_key}": [{{' + ", ".join(fields) + "}]}"
        if rng is not None:
            return pick_prompt(FORMAT_DYNAMIC_JSON_WRAPPERS, rng, split=split, schema=schema_str)
        return f"Return ONLY valid JSON matching: {schema_str}"

    def to_json_schema(self, img_size: tuple[int, int] | None = None) -> dict[str, Any]:
        """Build a strict JSON Schema (additionalProperties: false, exact bounds, enums, regexes)."""
        item_props: dict[str, Any] = {
            self.text_key: {"type": "string"},
        }
        required: list[str] = [self.text_key]

        if self.box_key:
            required.append(self.box_key)
            if self.coord_scale == "norm100":
                num_schema: dict[str, Any] = {"type": "number", "minimum": 0.0, "maximum": 100.0}
                box_desc = "Coordinates in [0.0, 100.0] image percentages (NOT 0-1000)."
            elif self.coord_scale == "pixel" and img_size:
                w, h = int(img_size[0]), int(img_size[1])
                num_schema = {"type": "integer", "minimum": 0, "maximum": max(w, h)}
                box_desc = f"Pixel coordinates on the {w}x{h} image (x in 0..{w}, y in 0..{h})."
            else:
                num_schema = {"type": "integer", "minimum": 0, "maximum": 1000}
                box_desc = "Normalized coordinates in [0, 1000]."

            if self.box_kind == "polygon":
                item_props[self.box_key] = {
                    "type": "array",
                    "description": box_desc,
                    "minItems": 3,
                    "items": {
                        "type": "array",
                        "minItems": 2,
                        "maxItems": 2,
                        "items": num_schema,
                    },
                }
            else:
                item_props[self.box_key] = {
                    "type": "array",
                    "description": box_desc,
                    "minItems": 4,
                    "maxItems": 4,
                    "items": num_schema,
                }

        for ef in self.extra_fields:
            required.append(ef)
            if ef == "type":
                item_props["type"] = {"type": ["string", "null"], "enum": _BLOCK_TYPE_ENUM + [None]}
            elif ef == "script":
                item_props["script"] = {"type": ["string", "null"], "pattern": r"^[A-Z][a-z]{3}$"}
            elif ef == "language":
                item_props["language"] = {
                    "type": ["string", "null"],
                    "pattern": r"^[A-Za-z]{2,3}(-[A-Za-z]{4})?(-[A-Za-z]{2}|\d{3})?$",
                }
            elif ef == "colors":
                item_props["colors"] = {
                    "type": ["array", "null"],
                    "items": {"type": "string", "pattern": r"^#[0-9A-Fa-f]{6}$"},
                }

        return {
            "type": "object",
            "additionalProperties": False,
            "required": [self.root_key],
            "properties": {
                self.root_key: {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": required,
                        "properties": item_props,
                    },
                }
            },
        }


def sample_dynamic_schema(rng: random.Random, task_complexity: float) -> DynamicSchemaSpec:
    root_key = rng.choice(["items", "regions", "detections", "lines", "text_items"])
    text_key = rng.choice(["text", "content", "transcription", "value"])
    include_box = task_complexity >= 0.45
    box_kind: Literal["bbox", "polygon"] = "polygon" if (task_complexity >= 0.72 and rng.random() < 0.65) else "bbox"
    box_key = (rng.choice(["polygon", "quad", "poly"]) if box_kind == "polygon" else rng.choice(["bbox", "box", "rect"])) if include_box else None
    coord_scale: CoordScale = rng.choice(["norm1000", "norm100", "pixel"] if task_complexity >= 0.45 else ["norm1000", "norm100"])

    pool = ["type", "language", "script", "colors"]
    k = 0 if task_complexity < 0.55 else (1 if task_complexity < 0.75 else rng.randint(2, 3))
    extra_fields = rng.sample(pool, k=min(k, len(pool)))
    return DynamicSchemaSpec(
        root_key=root_key,
        text_key=text_key,
        box_key=box_key,
        box_kind=box_kind,
        coord_scale=coord_scale,
        extra_fields=extra_fields,
    )


def _scale_pt(pt: Point, scale: CoordScale, img_size: tuple[int, int] | None) -> list[float | int]:
    if scale == "norm100":
        return [round(pt.x, 2), round(pt.y, 2)]
    if scale == "pixel" and img_size:
        return [int(round(pt.x * img_size[0] / 100.0)), int(round(pt.y * img_size[1] / 100.0))]
    return [int(round(pt.x * 10.0)), int(round(pt.y * 10.0))]


def _scale_bbox(bb: tuple[float, float, float, float], scale: CoordScale, img_size: tuple[int, int] | None) -> list[float | int]:
    if scale == "norm100":
        return [round(v, 2) for v in bb]
    if scale == "pixel" and img_size:
        W, H = img_size
        return [int(round(bb[0] * W / 100.0)), int(round(bb[1] * H / 100.0)), int(round(bb[2] * W / 100.0)), int(round(bb[3] * H / 100.0))]
    return [int(round(v * 10.0)) for v in bb]


def _unscale_to_norm100(val: float, axis_dim: int | None, scale: CoordScale) -> float:
    if scale == "norm100":
        return max(0.0, min(100.0, val))
    if scale == "pixel" and axis_dim and axis_dim > 0:
        return max(0.0, min(100.0, val * 100.0 / axis_dim))
    return max(0.0, min(100.0, val / 10.0))


def render_target(
    ann: OCRAnnotation,
    fmt: OutputFormat,
    img_size: tuple[int, int] | None = None,
    dynamic_spec: DynamicSchemaSpec | None = None,
) -> str:
    """Deterministically render canonical OCRAnnotation into the requested output format."""
    if fmt == "plain_text":
        if ann.no_text or not ann.objects:
            return ""
        blocks = []
        for obj in ann.objects:
            lns = [ln.text.strip() for ln in obj.lines if (ln.text or "").strip()]
            if lns:
                blocks.append("\n".join(lns))
        return "\n\n".join(blocks)

    if fmt == "markdown":
        if ann.no_text or not ann.objects:
            return ""
        parts: list[str] = []
        for obj in ann.objects:
            lns = [ln.text.strip() for ln in obj.lines if (ln.text or "").strip()]
            if not lns:
                continue
            joined = "\n".join(lns)
            if obj.type == "heading":
                parts.append("\n".join(f"# {l}" for l in lns))
            elif obj.type == "list_item":
                parts.append("\n".join(f"- {l}" if not l.startswith(("*", "•")) else l for l in lns))
            elif obj.type == "code":
                parts.append(f"```\n{joined}\n```")
            elif obj.type == "formula":
                parts.append(f"$$\n{joined}\n$$")
            elif obj.type == "kv_pair" and len(lns) >= 2:
                if len(lns) == 2:
                    parts.append(f"**{lns[0]}:** {lns[1]}")
                else:
                    parts.append(f"**{lns[0]}:**\n" + "\n".join(lns[1:]))
            else:
                parts.append(joined)
        return "\n\n".join(parts)

    if fmt == "xml_tagged":
        root = ET.Element("ocr")
        if ann.no_text or not ann.objects:
            root.set("no_text", "true")
            return ET.tostring(root, encoding="unicode")
        for obj in ann.objects:
            b = ET.SubElement(root, "block")
            if obj.type:
                b.set("type", obj.type)
            if obj.language:
                b.set("lang", obj.language)
            for ln in obj.lines:
                if ln.illegible and not (ln.text or "").strip():
                    continue
                le = ET.SubElement(b, "line")
                le.text = ln.text
        return ET.tostring(root, encoding="unicode")

    if fmt == "json_lines":
        lines = [ln.text for _, _, ln in ann.all_lines(include_illegible_empty=False)]
        return json.dumps({"lines": lines}, ensure_ascii=False)

    if fmt == "json_blocks":
        blocks = []
        for obj in ann.objects:
            lns = [ln for ln in obj.lines if not (ln.illegible and not (ln.text or "").strip())]
            if not lns:
                continue
            pts = [pt for ln in lns for pt in (ln.polygon or [])]
            bb = polygon_to_bbox(pts)
            rec: dict[str, Any] = {
                "type": obj.type,
                "text": "\n".join(ln.text for ln in lns),
            }
            if bb:
                rec["bbox"] = _scale_bbox(bb, "norm1000", img_size)
            blocks.append(rec)
        return json.dumps({"blocks": blocks}, ensure_ascii=False)

    if fmt == "json_pixels":
        items = []
        for _, _, ln in ann.all_lines(include_illegible_empty=False):
            rec_px: dict[str, Any] = {"text": ln.text}
            if ln.polygon:
                bb = polygon_to_bbox(ln.polygon)
                if bb:
                    rec_px["bbox"] = _scale_bbox(bb, "pixel", img_size)
            items.append(rec_px)
        return json.dumps({"items": items}, ensure_ascii=False)

    if fmt in ("json_dynamic", "json_schema_strict"):
        spec = dynamic_spec or DynamicSchemaSpec()
        items = []
        for _, obj, ln in ann.all_lines(include_illegible_empty=False):
            rec: dict[str, Any] = {spec.text_key: ln.text}
            if spec.box_key:
                if spec.box_kind == "polygon" and ln.polygon:
                    rec[spec.box_key] = [_scale_pt(pt, spec.coord_scale, img_size) for pt in ln.polygon]
                elif ln.polygon:
                    bb = polygon_to_bbox(ln.polygon)
                    if bb:
                        rec[spec.box_key] = _scale_bbox(bb, spec.coord_scale, img_size)
                elif fmt == "json_schema_strict":
                    # Skip lines missing required geometry under strict schema
                    continue
            for ef in spec.extra_fields:
                if ef == "type":
                    rec["type"] = obj.type
                elif ef == "language":
                    rec["language"] = obj.language
                elif ef == "script":
                    rec["script"] = obj.script
                elif ef == "colors":
                    rec["colors"] = obj.effective_line_colors(ln) or None
            items.append(rec)
        return json.dumps({spec.root_key: items}, ensure_ascii=False)

    if fmt == "json_canonical":
        return ann.model_dump_json(exclude_none=True)

    return ""


_FONT_WEIGHT_ALIASES: dict[str, str] = {
    "thin": "100",
    "hairline": "100",
    "extralight": "200",
    "extra-light": "200",
    "ultralight": "200",
    "light": "300",
    "normal": "400",
    "regular": "400",
    "book": "400",
    "medium": "500",
    "semibold": "600",
    "semi-bold": "600",
    "demibold": "600",
    "bold": "700",
    "extrabold": "800",
    "extra-bold": "800",
    "ultrabold": "800",
    "black": "900",
    "heavy": "900",
}
_VALID_FONT_WEIGHTS = {"100", "200", "300", "400", "500", "600", "700", "800", "900"}
_VALID_FONT_STYLES = {"normal", "italic", "oblique"}
_VALID_TEXT_CASES = {"lowercase", "uppercase", "title", "sentence", "mixed"}
_VALID_TEXT_ORIENTATIONS = {"horizontal", "vertical"}
_VALID_TEXT_ALIGNMENTS = {"left", "center", "right", "justify"}
_VALID_TEXT_DECORATIONS = {"none", "underline", "line-through", "overline", "outline", "shadow"}
_VALID_BLOCK_TYPES = set(_BLOCK_TYPE_ENUM)
_BCP47_RE = re.compile(r"^[A-Za-z]{2,3}(-[A-Za-z]{4})?(-[A-Za-z]{2}|\d{3})?$")
_SCRIPT_RE = re.compile(r"^[A-Z][a-z]{3}$")


def _normalize_canonical_dict(raw: dict[str, Any]) -> dict[str, Any]:
    """
    Normalize common CSS aliases and optional metadata fields in `json_canonical`
    predictions so minor enum variations (e.g. `font_weight: "bold"` -> `"700"`)
    don't zero out an otherwise accurate OCR annotation.
    """
    out = dict(raw)
    objs = out.get("objects")
    if not isinstance(objs, list):
        return out
    clean_objs: list[Any] = []
    for obj in objs:
        if not isinstance(obj, dict):
            clean_objs.append(obj)
            continue
        o = dict(obj)
        # Optional block type
        t = o.get("type")
        if isinstance(t, str):
            tl = t.strip().lower().replace("-", "_").replace(" ", "_")
            o["type"] = tl if tl in _VALID_BLOCK_TYPES else None
        elif t is not None:
            o["type"] = None

        # Optional language / script regexes
        lang = o.get("language")
        if not (isinstance(lang, str) and _BCP47_RE.match(lang.strip())):
            o["language"] = None
        else:
            o["language"] = lang.strip()

        scr = o.get("script")
        if isinstance(scr, str) and len(scr.strip()) == 4:
            cand = scr.strip()[0].upper() + scr.strip()[1:].lower()
            o["script"] = cand if _SCRIPT_RE.match(cand) else None
        else:
            o["script"] = None

        # Optional style dict
        st = o.get("style")
        if isinstance(st, dict):
            s = dict(st)
            fw = s.get("font_weight")
            if isinstance(fw, (int, float)):
                fw_s = str(int(round(fw / 100.0) * 100))
                s["font_weight"] = fw_s if fw_s in _VALID_FONT_WEIGHTS else None
            elif isinstance(fw, str):
                fw_l = fw.strip().lower()
                fw_mapped = _FONT_WEIGHT_ALIASES.get(fw_l, fw_l)
                s["font_weight"] = fw_mapped if fw_mapped in _VALID_FONT_WEIGHTS else None
            else:
                s["font_weight"] = None

            fs = s.get("font_style")
            if isinstance(fs, str) and fs.strip().lower() in _VALID_FONT_STYLES:
                s["font_style"] = fs.strip().lower()
            else:
                s["font_style"] = None

            tc = s.get("text_case")
            if isinstance(tc, str):
                tcl = tc.strip().lower().replace("_case", "").replace("-", "_")
                tcl = {"all_caps": "uppercase", "upper": "uppercase", "lower": "lowercase", "caps": "uppercase"}.get(tcl, tcl)
                s["text_case"] = tcl if tcl in _VALID_TEXT_CASES else None
            else:
                s["text_case"] = None

            to = s.get("text_orientation")
            if isinstance(to, str) and to.strip().lower() in _VALID_TEXT_ORIENTATIONS:
                s["text_orientation"] = to.strip().lower()
            else:
                s["text_orientation"] = None

            ta = s.get("text_alignment")
            if isinstance(ta, str):
                tal = ta.strip().lower()
                tal = {"justified": "justify", "centred": "center"}.get(tal, tal)
                s["text_alignment"] = tal if tal in _VALID_TEXT_ALIGNMENTS else None
            else:
                s["text_alignment"] = None

            td = s.get("text_decoration")
            if isinstance(td, str):
                tdl = td.strip().lower().replace("_", "-")
                tdl = {"strikethrough": "line-through", "strike": "line-through", "underlined": "underline"}.get(tdl, tdl)
                s["text_decoration"] = tdl if tdl in _VALID_TEXT_DECORATIONS else None
            else:
                s["text_decoration"] = None

            rot = s.get("rotation")
            if isinstance(rot, (int, float)):
                # Wrap angle into [-180, 180]
                r_val = ((float(rot) + 180.0) % 360.0) - 180.0
                s["rotation"] = r_val
            else:
                s["rotation"] = None
            o["style"] = s
        elif st is not None:
            o["style"] = None

        # Normalize line polygons (accept [x, y] pairs as well as {"x": x, "y": y})
        lns = o.get("lines")
        if isinstance(lns, list):
            clean_lns: list[Any] = []
            for ln in lns:
                if not isinstance(ln, dict):
                    clean_lns.append(ln)
                    continue
                lcopy = dict(ln)
                poly = lcopy.get("polygon")
                if isinstance(poly, list):
                    pts = []
                    for pt in poly:
                        if isinstance(pt, dict) and "x" in pt and "y" in pt:
                            pts.append(pt)
                        elif isinstance(pt, (list, tuple)) and len(pt) >= 2:
                            pts.append({"x": float(pt[0]), "y": float(pt[1])})
                    lcopy["polygon"] = pts if pts else None
                clean_lns.append(lcopy)
            o["lines"] = clean_lns
        clean_objs.append(o)
    out["objects"] = clean_objs
    return out


def parse_json_lenient(text: str) -> Any:
    """Extract & parse JSON from a model response (handles markdown fences & trailing text)."""
    s = (text or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s).strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass
    dec = json.JSONDecoder()
    for ch in ("{", "["):
        idx = s.find(ch)
        if idx >= 0:
            try:
                obj, _ = dec.raw_decode(s, idx)
                return obj
            except json.JSONDecodeError:
                continue
    raise ValueError("Could not parse valid JSON from output")


def parse_prediction_to_annotation(
    raw_text: str,
    fmt: OutputFormat,
    img_size: tuple[int, int] | None = None,
    dynamic_spec: DynamicSchemaSpec | None = None,
) -> tuple[OCRAnnotation | None, bool, str]:
    """
    Parse model output in `fmt` back into canonical OCRAnnotation for unified verification.
    Returns (annotation_or_none, format_valid, error_msg).
    """
    s = (raw_text or "").strip()
    W, H = img_size if img_size else (None, None)

    if fmt in ("plain_text", "markdown"):
        if not s:
            return OCRAnnotation(objects=[], no_text=True), True, ""
        # Strip markdown syntax cleanly so render_target(..., "markdown") round-trips to 1.0
        blocks_raw = [b.strip() for b in re.split(r"\n\s*\n", s) if b.strip()]
        objs: list[Text] = []
        for b in blocks_raw:
            b_clean = re.sub(r"^```[a-zA-Z0-9_-]*\n|\n```$", "", b).strip()
            b_clean = re.sub(r"^\$\$\n|\n\$\$$", "", b_clean).strip()
            lns: list[TextLine] = []
            for raw_ln in b_clean.splitlines():
                ln = raw_ln.strip()
                if not ln:
                    continue
                if fmt == "markdown":
                    ln = re.sub(r"^#{1,6}\s+", "", ln).strip()
                    ln = re.sub(r"^-\s+", "", ln).strip()
                    # Reverse render_target kv_pair: "**Key:** Val" or "**Key:**"
                    m_kv = re.match(r"^\*\*(.+?):\*\*\s*(.+)$", ln)
                    if m_kv:
                        lns.append(TextLine(text=m_kv.group(1).strip()))
                        lns.append(TextLine(text=m_kv.group(2).strip()))
                        continue
                    m_k_only = re.match(r"^\*\*(.+?):\*\*$", ln)
                    if m_k_only:
                        lns.append(TextLine(text=m_k_only.group(1).strip()))
                        continue
                if ln:
                    lns.append(TextLine(text=ln))
            if lns:
                objs.append(Text(lines=lns))
        return OCRAnnotation(objects=objs, no_text=(len(objs) == 0)), True, ""

    if fmt == "xml_tagged":
        try:
            xml_s = re.sub(r"^```(?:xml)?\s*|\s*```$", "", s).strip()
            root = ET.fromstring(xml_s)
            if root.tag != "ocr":
                return None, False, f"Root XML tag must be <ocr>, got <{root.tag}>"
            objs = []
            for b in root.findall("block"):
                lns = [TextLine(text=(le.text or "").strip()) for le in b.findall("line") if (le.text or "").strip()]
                if lns:
                    objs.append(Text(type=b.attrib.get("type") if b.attrib.get("type") in {
                        "paragraph", "heading", "list_item", "table_cell", "caption", "sign", "label", "code", "formula", "kv_pair"
                    } else None, lines=lns))
            return OCRAnnotation(objects=objs, no_text=(len(objs) == 0)), True, ""
        except Exception as e:
            return None, False, f"Invalid XML: {e}"

    if fmt == "json_canonical":
        try:
            d = parse_json_lenient(s)
            if not isinstance(d, dict) or not isinstance(d.get("objects"), list):
                return None, False, 'Expected {"objects": [...]}'
            d = _normalize_canonical_dict(d)
            ann = OCRAnnotation.model_validate(d)
            return ann, True, ""
        except Exception as e:
            return None, False, f"Invalid OCRAnnotation JSON: {e}"

    if fmt == "json_lines":
        try:
            d = parse_json_lenient(s)
            if not isinstance(d, dict) or not isinstance(d.get("lines"), list):
                return None, False, 'Expected {"lines": [...]}'
            lns = [TextLine(text=str(x)) for x in d["lines"] if str(x).strip()]
            objs = [Text(lines=lns)] if lns else []
            return OCRAnnotation(objects=objs, no_text=(len(objs) == 0)), True, ""
        except Exception as e:
            return None, False, str(e)

    if fmt == "json_blocks":
        try:
            d = parse_json_lenient(s)
            if not isinstance(d, dict) or not isinstance(d.get("blocks"), list):
                return None, False, 'Expected {"blocks": [...]}'
            objs = []
            for b in d["blocks"]:
                if not isinstance(b, dict):
                    continue
                txt = str(b.get("text") or "")
                bb = b.get("bbox")
                poly = _bbox_or_poly_to_points(bb, "norm1000", W, H) if bb else None
                lns = [TextLine(text=ln, polygon=poly) for ln in txt.splitlines() if ln.strip()] or ([TextLine(text="", polygon=poly)] if poly else [])
                if lns:
                    btype = b.get("type")
                    objs.append(Text(type=btype if btype in {
                        "paragraph", "heading", "list_item", "table_cell", "caption", "sign", "label", "code", "formula", "kv_pair"
                    } else None, lines=lns))
            return OCRAnnotation(objects=objs, no_text=(len(objs) == 0)), True, ""
        except Exception as e:
            return None, False, str(e)

    if fmt == "json_pixels":
        try:
            d = parse_json_lenient(s)
            if not isinstance(d, dict) or not isinstance(d.get("items"), list):
                return None, False, 'Expected {"items": [...]}'
            objs = []
            for it in d["items"]:
                if not isinstance(it, dict) or "text" not in it:
                    return None, False, 'Missing required key "text"'
                bb = it.get("bbox")
                poly = _bbox_or_poly_to_points(bb, "pixel", W, H) if bb is not None else None
                ln = TextLine(text=str(it["text"]), polygon=poly)
                objs.append(Text(lines=[ln]))
            return OCRAnnotation(objects=objs, no_text=(len(objs) == 0)), True, ""
        except Exception as e:
            return None, False, str(e)

    if fmt in ("json_dynamic", "json_schema_strict"):
        spec = dynamic_spec or DynamicSchemaSpec()
        try:
            d = parse_json_lenient(s)
            if not isinstance(d, dict) or not isinstance(d.get(spec.root_key), list):
                return None, False, f'Expected {{"{spec.root_key}": [...]}}'
            objs = []
            for it in d[spec.root_key]:
                if not isinstance(it, dict) or spec.text_key not in it:
                    return None, False, f'Missing required key "{spec.text_key}"'
                poly = None
                if spec.box_key and it.get(spec.box_key) is not None:
                    poly = _bbox_or_poly_to_points(it[spec.box_key], spec.coord_scale, W, H)
                colors = it.get("colors") if "colors" in spec.extra_fields else None
                btype = it.get("type") if "type" in spec.extra_fields else None
                lang = it.get("language") if "language" in spec.extra_fields else None
                sc = it.get("script") if "script" in spec.extra_fields else None
                ln = TextLine(text=str(it[spec.text_key]), polygon=poly)
                objs.append(Text(
                    type=btype if btype in {"paragraph", "heading", "list_item", "table_cell", "caption", "sign", "label", "code", "formula", "kv_pair"} else None,
                    language=lang if isinstance(lang, str) and re.match(r"^[A-Za-z]{2,3}(-[A-Za-z]{4})?(-[A-Za-z]{2}|\d{3})?$", lang) else None,
                    script=sc if isinstance(sc, str) and re.match(r"^[A-Z][a-z]{3}$", sc) else None,
                    colors=colors if isinstance(colors, list) else None,
                    lines=[ln],
                ))
            return OCRAnnotation(objects=objs, no_text=(len(objs) == 0)), True, ""
        except Exception as e:
            return None, False, str(e)

    return None, False, f"Unsupported format {fmt}"


def _bbox_or_poly_to_points(raw: Any, scale: CoordScale, W: int | None, H: int | None) -> list[Point] | None:
    if not isinstance(raw, list) or not raw:
        return None
    if len(raw) == 4 and all(isinstance(v, (int, float)) for v in raw):
        x0 = _unscale_to_norm100(float(raw[0]), W, scale)
        y0 = _unscale_to_norm100(float(raw[1]), H, scale)
        x1 = _unscale_to_norm100(float(raw[2]), W, scale)
        y1 = _unscale_to_norm100(float(raw[3]), H, scale)
        if x1 < x0:
            x0, x1 = x1, x0
        if y1 < y0:
            y0, y1 = y1, y0
        return [Point(x=x0, y=y0), Point(x=x1, y=y0), Point(x=x1, y=y1), Point(x=x0, y=y1)]
    pts = []
    for p in raw:
        if isinstance(p, (list, tuple)) and len(p) == 2:
            pts.append(Point(x=_unscale_to_norm100(float(p[0]), W, scale), y=_unscale_to_norm100(float(p[1]), H, scale)))
        elif isinstance(p, dict) and "x" in p and "y" in p:
            pts.append(Point(x=_unscale_to_norm100(float(p["x"]), W, scale), y=_unscale_to_norm100(float(p["y"]), H, scale)))
    return pts if len(pts) >= 3 else None
