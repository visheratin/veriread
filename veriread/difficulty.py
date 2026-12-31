"""Objective image_complexity scorer (0.0 -> 1.0) for curriculum sampling."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from .schema import OCRAnnotation, polygon_tilt_deg, polygon_to_bbox

# Hand-set category complexity priors in [0.0, 1.0], combined with annotation-derived density/geometry/script/legibility features.
CATEGORY_COMPLEXITY_PRIOR: dict[str, float] = {
    # Clean born-digital / simple UI / negative controls
    "A1": 0.15, "A7": 0.25, "A8": 0.25, "A10": 0.20, "A11": 0.20,
    "A12": 0.25, "A13": 0.22, "A17": 0.30, "A21": 0.25, "A24": 0.22,
    "B9": 0.15, "B12": 0.15,
    # Medium structured docs, tables, forms, receipts, IDs, diagrams, puzzles
    "A2": 0.45, "A3": 0.45, "A5": 0.45, "A6": 0.45, "A9": 0.50,
    "A15": 0.45, "A16": 0.45, "A18": 0.55, "A20": 0.45, "A22": 0.50,
    "A23": 0.50, "A25": 0.60, "A26": 0.50,
    # Hard manuscripts, archival maps, wild scene text, graffiti, typography, extreme optical
    "A4": 0.85, "A14": 0.80, "A19": 0.85,
    "B1": 0.65, "B2": 0.65, "B3": 0.60, "B4": 0.70, "B5": 0.70,
    "B6": 0.70, "B7": 0.65, "B8": 0.70, "B10": 0.65, "B11": 0.65,
    "B13": 0.75, "B14": 0.85, "B15": 0.92,
}

HARD_SCRIPTS = {"Hant", "Hans", "Jpan", "Hang", "Arab", "Deva", "Thai", "Telu", "Taml", "Knda", "Mlym", "Beng", "Ethi", "Hebr", "Khmer", "Mymr", "Tibt"}


@dataclass
class ImageComplexityBreakdown:
    score: float
    category_prior: float
    density_score: float
    geometry_score: float
    script_score: float
    legibility_score: float
    n_lines: int
    n_chars: int
    median_line_h_pct: float
    needs_zoom: bool


def score_image_complexity(
    ann: OCRAnnotation,
    code: str = "",
    meta: dict[str, Any] | None = None,
) -> ImageComplexityBreakdown:
    """
    Compute a deterministic, interpretable image_complexity score in [0.0, 1.0]
    from the canonical OCRAnnotation and optional metadata.jsonl row.
    """
    meta = meta or {}
    cat_prior = CATEGORY_COMPLEXITY_PRIOR.get(code, 0.55 if code.startswith("BI") else 0.50)

    all_lines = ann.all_lines(include_illegible_empty=True)
    n_lines = len(all_lines)
    n_chars = sum(len(ln.text or "") for _, _, ln in all_lines)
    n_ill = sum(1 for _, _, ln in all_lines if ln.illegible)

    # 1. Text density (log-scaled lines & chars)
    line_d = min(1.0, math.log1p(n_lines) / math.log1p(120))
    char_d = min(1.0, math.log1p(n_chars) / math.log1p(3500))
    density_score = 0.55 * line_d + 0.45 * char_d

    # 2. Geometry difficulty (small text height, rotated/tilted quads, vertical text)
    heights: list[float] = []
    tilts: list[float] = []
    vertical_cnt = 0
    for _, obj, ln in all_lines:
        bb = polygon_to_bbox(ln.polygon)
        if bb:
            h = max(0.0, bb[3] - bb[1])
            w = max(0.0, bb[2] - bb[0])
            heights.append(min(h, w) if (obj.style and obj.style.text_orientation == "vertical") else h)
        if ln.polygon:
            tilts.append(polygon_tilt_deg(ln.polygon))
        if obj.style and obj.style.text_orientation == "vertical":
            vertical_cnt += 1

    heights.sort()
    med_h = heights[len(heights) // 2] if heights else 5.0
    # Tiny text (< 1.5% of image height) scores near 1.0; large (> 6%) scores near 0.0
    tiny_score = max(0.0, min(1.0, (5.0 - med_h) / 4.2)) if heights else 0.0
    max_tilt = max(tilts) if tilts else 0.0
    mean_tilt = (sum(tilts) / len(tilts)) if tilts else 0.0
    tilt_score = min(1.0, (0.5 * min(45.0, mean_tilt) + 0.5 * min(45.0, max_tilt)) / 30.0)
    vert_bonus = 0.25 if (n_lines > 0 and vertical_cnt / n_lines >= 0.2) else 0.0
    geometry_score = min(1.0, 0.55 * tiny_score + 0.35 * tilt_score + vert_bonus)

    # 3. Script & multilingual diversity
    scripts = {obj.script for obj in ann.objects if obj.script}
    for sc in (meta.get("script") or []):
        if isinstance(sc, str):
            scripts.add(sc)
    has_hard_script = any(s in HARD_SCRIPTS for s in scripts)
    multi_script = len(scripts) >= 2
    script_score = (0.65 if has_hard_script else 0.15) + (0.35 if multi_script else 0.0)
    script_score = min(1.0, script_score)

    # 4. Legibility / degradation fraction
    ill_frac = (n_ill / n_lines) if n_lines > 0 else 0.0
    legibility_score = min(1.0, ill_frac * 2.5)

    # Weighted blend
    if ann.no_text or n_lines == 0:
        # Negative no-text images are low visual-OCR complexity
        score = round(min(0.25, cat_prior), 4)
    else:
        raw = (
            0.30 * cat_prior
            + 0.25 * density_score
            + 0.25 * geometry_score
            + 0.10 * script_score
            + 0.10 * legibility_score
        )
        score = round(max(0.0, min(1.0, raw)), 4)

    needs_zoom = (med_h < 2.2) or (n_lines >= 30) or (ill_frac >= 0.15)
    return ImageComplexityBreakdown(
        score=score,
        category_prior=round(cat_prior, 3),
        density_score=round(density_score, 3),
        geometry_score=round(geometry_score, 3),
        script_score=round(script_score, 3),
        legibility_score=round(legibility_score, 3),
        n_lines=n_lines,
        n_chars=n_chars,
        median_line_h_pct=round(med_h, 3),
        needs_zoom=needs_zoom,
    )
