"""Exact image and polygon geometric transforms for orientation/mirror trap tasks."""
from __future__ import annotations

from typing import Literal

from PIL import Image, ImageOps

from .schema import OCRAnnotation, Point, Text, TextLine

ImageTransform = Literal["rot90", "rot180", "rot270", "mirror_h"]

VALID_TRANSFORMS: tuple[ImageTransform, ...] = ("rot90", "rot180", "rot270", "mirror_h")

# Human-readable description of the applied distortion and the inverse tool action to undo it.
TRANSFORM_METADATA: dict[ImageTransform, dict[str, object]] = {
    "rot90": {
        "label": "rotated 90 degrees clockwise",
        "undo_tool": "rotate_view",
        "undo_angle_deg": 270,
        "alt_undo_angle_deg": -90,
    },
    "rot180": {
        "label": "upside down (rotated 180 degrees)",
        "undo_tool": "rotate_view",
        "undo_angle_deg": 180,
        "alt_undo_angle_deg": -180,
    },
    "rot270": {
        "label": "rotated 270 degrees clockwise (90 degrees counter-clockwise)",
        "undo_tool": "rotate_view",
        "undo_angle_deg": 90,
        "alt_undo_angle_deg": -270,
    },
    "mirror_h": {
        "label": "horizontally mirrored",
        "undo_tool": "flip_view",
        "undo_direction": "horizontal",
    },
}


def transform_image(im: Image.Image, transform: ImageTransform | None) -> Image.Image:
    """Apply an exact orientation or mirror transform to a PIL image."""
    if not transform:
        return im
    if transform == "rot90":
        # PIL rotate is CCW, so -90 is 90 deg CW
        return im.rotate(-90, expand=True)
    if transform == "rot180":
        return im.rotate(180, expand=True)
    if transform == "rot270":
        return im.rotate(90, expand=True)
    if transform == "mirror_h":
        return ImageOps.mirror(im)
    raise ValueError(f"Unsupported transform: {transform}")


def transform_image_size(
    img_size: tuple[int, int] | None,
    transform: ImageTransform | None,
) -> tuple[int, int] | None:
    if not img_size or not transform:
        return img_size
    w, h = img_size
    if transform in ("rot90", "rot270"):
        return (h, w)
    return (w, h)


def transform_point(pt: Point, transform: ImageTransform | None) -> Point:
    """Transform a normalized [0.0, 100.0] point identically to `transform_image`."""
    x, y = pt.x, pt.y
    if not transform:
        return Point(x=x, y=y)
    if transform == "rot90":
        # (x, y) -> (100 - y, x)
        return Point(x=round(100.0 - y, 4), y=round(x, 4))
    if transform == "rot180":
        return Point(x=round(100.0 - x, 4), y=round(100.0 - y, 4))
    if transform == "rot270":
        # (x, y) -> (y, 100 - x)
        return Point(x=round(y, 4), y=round(100.0 - x, 4))
    if transform == "mirror_h":
        return Point(x=round(100.0 - x, 4), y=round(y, 4))
    raise ValueError(f"Unsupported transform: {transform}")


def transform_polygon(poly: list[Point] | None, transform: ImageTransform | None) -> list[Point] | None:
    if not poly:
        return poly
    if not transform:
        return [Point(x=p.x, y=p.y) for p in poly]
    pts = [transform_point(p, transform) for p in poly]
    # Horizontal mirror reverses winding order; reverse to keep clockwise vertex order
    if transform == "mirror_h":
        pts = list(reversed(pts))
    return pts


def transform_annotation(ann: OCRAnnotation, transform: ImageTransform | None) -> OCRAnnotation:
    """Return a copy of `ann` with all polygons transformed to match `transform_image`."""
    if not transform:
        return ann
    out_objs: list[Text] = []
    for obj in ann.objects:
        new_lines = [
            TextLine(
                text=ln.text,
                colors=list(ln.colors) if ln.colors else None,
                polygon=transform_polygon(ln.polygon, transform),
                illegible=ln.illegible,
            )
            for ln in obj.lines
        ]
        out_objs.append(
            Text(
                description=obj.description,
                type=obj.type,
                language=obj.language,
                script=obj.script,
                colors=list(obj.colors) if obj.colors else None,
                lines=new_lines,
                style=obj.style.model_copy() if obj.style else None,
            )
        )
    return OCRAnnotation(
        objects=out_objs,
        no_text=ann.no_text,
        structures=ann.structures,
    )
