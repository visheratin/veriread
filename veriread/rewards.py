"""Verifiable, decomposed RewardEngine (zero LLM judge) with grounded/counterfactual tool credit & strict JSON Schema."""
from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any

from .formats import parse_json_lenient, parse_prediction_to_annotation
from .json_schema_validator import validate_json_schema
from .rl_hygiene import detect_repetition_loop
from .schema import OCRAnnotation, Point, Text, TextLine, bbox_iou, polygon_iou, polygon_to_bbox
from .tasks import TaskSpec, _color_family
from .tools import ToolCallRecord
from .transforms import TRANSFORM_METADATA


@dataclass
class RewardBreakdown:
    total: float
    format_reward: float = 0.0
    text_reward: float = 0.0
    geometry_reward: float = 0.0
    grouping_reward: float = 0.0
    attribute_reward: float = 0.0
    vqa_reward: float = 0.0
    tool_bonus: float = 0.0
    length_penalty: float = 0.0
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": round(self.total, 4),
            "format_reward": round(self.format_reward, 4),
            "text_reward": round(self.text_reward, 4),
            "geometry_reward": round(self.geometry_reward, 4),
            "grouping_reward": round(self.grouping_reward, 4),
            "attribute_reward": round(self.attribute_reward, 4),
            "vqa_reward": round(self.vqa_reward, 4),
            "tool_bonus": round(self.tool_bonus, 4),
            "length_penalty": round(self.length_penalty, 4),
            "details": self.details,
        }


def _norm_str(s: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s or "").strip())


def _norm_compact(s: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", s or "")).lower()


def _text_sim(a: str, b: str) -> float:
    na, nb = _norm_compact(a), _norm_compact(b)
    if not na and not nb:
        return 1.0
    if not na or not nb:
        return 0.0
    compact_sim = SequenceMatcher(None, na, nb, autojunk=False).ratio()
    sa, sb = _norm_str(a), _norm_str(b)
    exact_sim = SequenceMatcher(None, sa, sb, autojunk=False).ratio()
    return 0.85 * compact_sim + 0.15 * exact_sim


def _hex_color_sim(c1: str, c2: str) -> float:
    """Perceptual RGB-weighted color similarity in [0, 1]."""
    try:
        h1, h2 = c1.lstrip("#"), c2.lstrip("#")
        r1, g1, b1 = int(h1[0:2], 16), int(h1[2:4], 16), int(h1[4:6], 16)
        r2, g2, b2 = int(h2[0:2], 16), int(h2[2:4], 16), int(h2[4:6], 16)
        rmean = 0.5 * (r1 + r2)
        dr, dg, db = r1 - r2, g1 - g2, b1 - b2
        dist = math.sqrt((2 + rmean / 256) * dr * dr + 4 * dg * dg + (2 + (255 - rmean) / 256) * db * db)
        return max(0.0, 1.0 - dist / 765.0)
    except Exception:
        return 0.0


def _raster_mask_iou(
    gt_polys: list[list[Point]],
    pr_polys: list[list[Point]],
    grid: int = 100,
) -> float:
    ga = bytearray(grid * grid)
    gb = bytearray(grid * grid)
    for poly in gt_polys:
        bb = polygon_to_bbox(poly)
        if not bb:
            continue
        for y in range(max(0, int(bb[1])), min(grid, int(bb[3] + 0.999))):
            row = y * grid
            for x in range(max(0, int(bb[0])), min(grid, int(bb[2] + 0.999))):
                ga[row + x] = 1
    for poly in pr_polys:
        bb = polygon_to_bbox(poly)
        if not bb:
            continue
        for y in range(max(0, int(bb[1])), min(grid, int(bb[3] + 0.999))):
            row = y * grid
            for x in range(max(0, int(bb[0])), min(grid, int(bb[2] + 0.999))):
                gb[row + x] = 1
    inter = sum(1 for a, b in zip(ga, gb) if a and b)
    union = sum(1 for a, b in zip(ga, gb) if a or b)
    return 1.0 if union == 0 else inter / union


def _boxes_intersect(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def _greedy_match_lines(
    gt_lines: list[tuple[int, Text, TextLine]],
    pr_lines: list[tuple[int, Text, TextLine]],
    use_bbox_only: bool = False,
) -> list[tuple[int, int, float, float]]:
    candidates: list[tuple[float, int, int, float, float]] = []
    for gi, (_, _, gl) in enumerate(gt_lines):
        for pi, (_, _, pl) in enumerate(pr_lines):
            ts = _text_sim(gl.text, pl.text)
            if gl.polygon and pl.polygon:
                iou = bbox_iou(polygon_to_bbox(gl.polygon), polygon_to_bbox(pl.polygon)) if use_bbox_only else polygon_iou(gl.polygon, pl.polygon)
                score = 0.65 * iou + 0.35 * ts
                if iou >= 0.10 or ts >= 0.60:
                    candidates.append((score, gi, pi, iou, ts))
            else:
                if ts >= 0.35:
                    candidates.append((ts, gi, pi, 0.0, ts))
    candidates.sort(key=lambda x: -x[0])
    used_g, used_p = set(), set()
    matches: list[tuple[int, int, float, float]] = []
    for _, gi, pi, iou, ts in candidates:
        if gi in used_g or pi in used_p:
            continue
        used_g.add(gi)
        used_p.add(pi)
        matches.append((gi, pi, iou, ts))
    return matches


def _grouping_f1(
    matches: list[tuple[int, int, float, float]],
    gt_lines: list[tuple[int, Text, TextLine]],
    pr_lines: list[tuple[int, Text, TextLine]],
) -> float:
    if len(matches) < 2:
        return 1.0 if matches else 0.0
    tp = fp = fn = 0
    for i in range(len(matches)):
        gi1, pi1, _, _ = matches[i]
        for j in range(i + 1, len(matches)):
            gi2, pi2, _, _ = matches[j]
            same_gt = gt_lines[gi1][0] == gt_lines[gi2][0]
            same_pr = pr_lines[pi1][0] == pr_lines[pi2][0]
            if same_gt and same_pr:
                tp += 1
            elif same_pr and not same_gt:
                fp += 1
            elif same_gt and not same_pr:
                fn += 1
    if tp == 0 and fp == 0 and fn == 0:
        return 1.0
    denom = 2 * tp + fp + fn
    return (2 * tp / denom) if denom > 0 else 0.0


def _score_unit_tests(prediction: str, unit_tests: dict[str, Any]) -> tuple[float, dict[str, Any]]:
    """Evaluate olmOCR-2 style present / absent / order assertions."""
    pred_low = _norm_str(prediction).lower()
    pred_compact = _norm_compact(prediction)
    present_list: list[str] = unit_tests.get("present") or []
    absent_list: list[str] = unit_tests.get("absent") or []
    order_list: list[list[str]] = unit_tests.get("order") or []

    passed = 0
    total = 0
    pres_ok = 0
    for p in present_list:
        total += 1
        pc = _norm_compact(p)
        if pc and pc in pred_compact:
            passed += 1
            pres_ok += 1

    abs_ok = 0
    for a in absent_list:
        total += 1
        ac = _norm_compact(a)
        if ac not in pred_compact:
            passed += 1
            abs_ok += 1

    ord_ok = 0
    for pair in order_list:
        if len(pair) != 2:
            continue
        total += 1
        pa, pb = _norm_compact(pair[0]), _norm_compact(pair[1])
        ia, ib = pred_compact.find(pa), pred_compact.find(pb)
        if ia >= 0 and ib >= 0 and ia < ib:
            passed += 1
            ord_ok += 1

    score = (passed / total) if total > 0 else 1.0
    return score, {
        "unit_tests_passed": passed,
        "unit_tests_total": total,
        "present_passed": pres_ok,
        "absent_passed": abs_ok,
        "order_passed": ord_ok,
    }


def _compute_grounded_tool_bonus(
    task: TaskSpec,
    base_quality: float,
    tool_calls_used: int,
    tool_history: list[ToolCallRecord] | None,
) -> tuple[float, dict[str, Any]]:
    """
    Grounded / counterfactual anti-placebo tool credit assignment:
      - Positive credit is strictly gated on final `base_quality >= 0.60` (scaled by `base_quality`),
        so placebo tool calls on wrong answers earn 0.
      - Spatial tools (`crop_zoom`, `enhance_view` with box, `highlight_box`) earn credit only if
        their box actually intersects GT text (or the task's evidence/region box).
      - On orientation/mirror traps, calling the compensating `rotate_view` or `flip_view` earns grounded credit.
      - Duplicate, failed, or excessive spam calls incur explicit penalties regardless of answer quality.
    """
    if tool_calls_used <= 0 and not tool_history:
        return 0.0, {}

    hist = tool_history or []
    n_calls = len(hist) if hist else tool_calls_used
    penalty = 0.0
    if n_calls > 4:
        penalty -= 0.05 * (n_calls - 4)

    if not hist:
        # Backward-compatible fallback when only tool_calls_used integer is provided
        bonus = (0.03 * base_quality) if (task.image_complexity >= 0.55 and base_quality >= 0.60 and n_calls <= 3) else 0.0
        return round(bonus + penalty, 4), {"tool_calls": n_calls}

    # Build target spatial boxes (evidence/region preferred, else all GT line boxes)
    target_boxes: list[tuple[float, float, float, float]] = []
    if task.metadata.get("evidence_box_norm100"):
        b = task.metadata["evidence_box_norm100"]
        target_boxes.append((float(b[0]), float(b[1]), float(b[2]), float(b[3])))
    elif task.metadata.get("region_norm100"):
        b = task.metadata["region_norm100"]
        target_boxes.append((float(b[0]), float(b[1]), float(b[2]), float(b[3])))
    elif task.target_annotation:
        for _, _, ln in task.target_annotation.all_lines():
            bb = polygon_to_bbox(ln.polygon)
            if bb:
                target_boxes.append(bb)

    raw_credit = 0.0
    grounded_hits = 0
    aux_useful = 0
    empty_crops = 0
    dup_calls = 0
    failed_calls = 0
    fixed_orientation = False

    tr_meta = TRANSFORM_METADATA.get(task.image_transform) if task.image_transform else None

    # Check whether the task has a specific localized target box (vs full-page OCR)
    has_specific_target = bool(task.metadata.get("evidence_box_norm100") or task.metadata.get("region_norm100"))

    for rec in hist:
        if not rec.ok:
            failed_calls += 1
            penalty -= 0.03
            continue
        if rec.is_duplicate:
            dup_calls += 1
            penalty -= 0.04
            continue

        # Check orientation-fix grounding
        if tr_meta:
            if tr_meta["undo_tool"] == "rotate_view" and rec.name == "rotate_view":
                ang = float(rec.arguments.get("angle_deg", 0.0)) % 360.0
                expected = float(tr_meta["undo_angle_deg"]) % 360.0
                if abs(ang - expected) <= 15.0 or abs((ang - expected + 360.0) % 360.0) <= 15.0:
                    if not fixed_orientation:
                        fixed_orientation = True
                        raw_credit += 0.025
                    continue
            elif tr_meta["undo_tool"] == "flip_view" and rec.name == "flip_view":
                if str(rec.arguments.get("direction", "")).lower() == str(tr_meta["undo_direction"]):
                    if not fixed_orientation:
                        fixed_orientation = True
                        raw_credit += 0.025
                    continue

        # Check spatial box grounding (mask_region intentionally masks background/distractors, so don't penalize it)
        if rec.box_norm100 is not None and rec.name != "mask_region" and target_boxes:
            if any(_boxes_intersect(rec.box_norm100, tb) for tb in target_boxes):
                grounded_hits += 1
                # Only grant positive crop credit for a focused crop on a specific target region/evidence task,
                # never for arbitrary crops on general full-page OCR (prevents tool-bonus farming).
                bx0, by0, bx1, by1 = rec.box_norm100
                crop_area_frac = max(0.0, (bx1 - bx0) * (by1 - by0)) / 10000.0
                if has_specific_target and grounded_hits == 1 and crop_area_frac <= 0.40:
                    raw_credit += 0.015
            else:
                empty_crops += 1
                penalty -= 0.015
        elif rec.name in ("draw_ruler", "grid_overlay", "enhance_view", "mask_region"):
            aux_useful += 1

    # Gentle step-efficiency penalty for ungrounded/unnecessary calls beyond 1
    useful_calls = grounded_hits + (1 if fixed_orientation else 0) + aux_useful
    unnecessary_calls = max(0, n_calls - max(1, useful_calls) - empty_crops - dup_calls - failed_calls)
    if unnecessary_calls > 0:
        penalty -= min(0.048, 0.012 * unnecessary_calls)

    # Gate all positive credit on final answer quality >= 0.70
    gated_credit = min(0.03, raw_credit) * base_quality if base_quality >= 0.70 else 0.0
    total_tool = round(gated_credit + penalty, 4)
    return total_tool, {
        "grounded_hits": grounded_hits,
        "empty_crops": empty_crops,
        "duplicate_calls": dup_calls,
        "failed_calls": failed_calls,
        "unnecessary_calls": unnecessary_calls,
        "fixed_orientation": fixed_orientation,
        "tool_credit_gated": round(gated_credit, 4),
        "tool_penalty": round(penalty, 4),
    }


class RewardEngine:
    """Computes verifiable scalar + decomposed rewards for any TaskSpec and model response."""

    def score(
        self,
        task: TaskSpec,
        prediction: str,
        tool_calls_used: int = 0,
        truncated: bool = False,
        tool_history: list[ToolCallRecord] | None = None,
    ) -> RewardBreakdown:
        len_pen = -0.15 if truncated else 0.0
        is_json_fmt = task.output_format in (
            "json_lines", "json_blocks", "json_dynamic", "json_schema_strict", "json_canonical", "vqa_json"
        )
        is_loop, loop_pen = detect_repetition_loop(prediction, is_structured_json=is_json_fmt)
        if is_loop:
            len_pen -= loop_pen

        if task.output_format in ("vqa_short", "vqa_json"):
            return self._score_vqa(task, prediction, tool_calls_used, tool_history, len_pen, is_loop)

        # Strict JSON Schema check when requested
        schema_errors: list[str] = []
        schema_fmt_r = 1.0
        if task.json_schema is not None:
            try:
                parsed_raw = parse_json_lenient(prediction)
                schema_errors = validate_json_schema(parsed_raw, task.json_schema)
            except Exception as e:
                schema_errors = [f"JSON parse error: {e}"]
            if schema_errors:
                # Soften minor numeric-bound overflows (e.g. bbox coord slightly > width/1000)
                # so the model still gets text/geometry gradient instead of a hard 0.0 cliff.
                only_numeric_bounds = all(("< minimum " in e or "> maximum " in e) for e in schema_errors)
                if only_numeric_bounds:
                    schema_fmt_r = 0.70
                else:
                    t_bonus, t_det = _compute_grounded_tool_bonus(task, 0.0, tool_calls_used, tool_history)
                    return RewardBreakdown(
                        total=max(0.0, min(1.0, len_pen + t_bonus)),
                        format_reward=0.0,
                        tool_bonus=t_bonus,
                        length_penalty=len_pen,
                        details={
                            "schema_valid": False,
                            "schema_errors": schema_errors[:5],
                            "repetition_loop": is_loop,
                            **t_det,
                        },
                    )

        pred_ann, fmt_ok, err = parse_prediction_to_annotation(
            prediction, task.output_format, img_size=task.image_size, dynamic_spec=task.dynamic_spec
        )
        if not fmt_ok or pred_ann is None:
            t_bonus, t_det = _compute_grounded_tool_bonus(task, 0.0, tool_calls_used, tool_history)
            return RewardBreakdown(
                total=max(0.0, min(1.0, len_pen + t_bonus)),
                format_reward=0.0,
                tool_bonus=t_bonus,
                length_penalty=len_pen,
                details={"parse_error": err, "repetition_loop": is_loop, **t_det},
            )

        gt_ann = task.target_annotation or OCRAnnotation(objects=[], no_text=True)
        gt_lines = gt_ann.all_lines(include_illegible_empty=False)
        pr_lines = pred_ann.all_lines(include_illegible_empty=False)

        # Negative / empty target handling
        if not gt_lines:
            is_empty_pred = len(pr_lines) == 0
            r_text = 1.0 if is_empty_pred else 0.0
            base = 0.25 + 0.75 * r_text
            t_bonus, t_det = _compute_grounded_tool_bonus(task, r_text, tool_calls_used, tool_history)
            total = max(0.0, min(1.0, base + t_bonus + len_pen))
            return RewardBreakdown(
                total=total,
                format_reward=1.0,
                text_reward=r_text,
                geometry_reward=r_text,
                tool_bonus=t_bonus,
                length_penalty=len_pen,
                details={"gt_empty": True, "pred_lines": len(pr_lines), "repetition_loop": is_loop, **t_det},
            )

        # Page-level text similarity
        gt_page = "".join(ln.text for _, _, ln in gt_lines)
        pr_page = "".join(ln.text for _, _, ln in pr_lines)
        page_sim = _text_sim(gt_page, pr_page)

        # Line-level matching
        use_bbox_only = (
            task.output_format in ("json_dynamic", "json_schema_strict")
            and task.dynamic_spec is not None
            and task.dynamic_spec.box_kind == "bbox"
        )
        matches = _greedy_match_lines(gt_lines, pr_lines, use_bbox_only=use_bbox_only)
        denom = max(len(gt_lines), len(pr_lines))
        recall_f1 = (2.0 * len(matches) / (len(gt_lines) + len(pr_lines))) if (gt_lines or pr_lines) else 1.0
        matched_text_sim = (sum(m[3] for m in matches) / denom) if denom > 0 else 0.0
        text_reward = 0.55 * page_sim + 0.45 * matched_text_sim

        # Unit-test OCR blending (olmOCR-2 style presence/absence/order)
        unit_det: dict[str, Any] = {}
        if task.task_type == "unit_test_ocr" and task.metadata.get("unit_tests"):
            ut_score, unit_det = _score_unit_tests(prediction, task.metadata["unit_tests"])
            text_reward = 0.55 * ut_score + 0.45 * text_reward

        # Geometry reward
        has_geom = task.output_format in ("json_canonical", "json_blocks") or (
            task.output_format in ("json_dynamic", "json_schema_strict")
            and task.dynamic_spec is not None
            and task.dynamic_spec.box_key is not None
        )
        geom_reward = 0.0
        mask_iou = 0.0
        mean_poly_iou = 0.0
        if has_geom:
            if task.output_format == "json_blocks":
                gt_bpolys = []
                for o in gt_ann.objects:
                    pts = [
                        pt
                        for ln in o.lines
                        if not (ln.illegible and not (ln.text or "").strip())
                        for pt in (ln.polygon or [])
                    ]
                    bb = polygon_to_bbox(pts)
                    if bb:
                        gt_bpolys.append([Point(x=bb[0], y=bb[1]), Point(x=bb[2], y=bb[1]), Point(x=bb[2], y=bb[3]), Point(x=bb[0], y=bb[3])])
                pr_bpolys = []
                for o in pred_ann.objects:
                    pts = [pt for ln in o.lines for pt in (ln.polygon or [])]
                    bb = polygon_to_bbox(pts)
                    if bb:
                        pr_bpolys.append([Point(x=bb[0], y=bb[1]), Point(x=bb[2], y=bb[1]), Point(x=bb[2], y=bb[3]), Point(x=bb[0], y=bb[3])])
                mask_iou = _raster_mask_iou(gt_bpolys, pr_bpolys)
                if gt_bpolys and pr_bpolys:
                    used = set()
                    ious = []
                    for gp in gt_bpolys:
                        best_j, best_v = -1, 0.0
                        for j, pp in enumerate(pr_bpolys):
                            if j in used:
                                continue
                            v = polygon_iou(gp, pp)
                            if v > best_v:
                                best_v, best_j = v, j
                        if best_j >= 0:
                            used.add(best_j)
                            ious.append(best_v)
                    mean_poly_iou = sum(ious) / max(len(gt_bpolys), len(pr_bpolys))
                geom_reward = 0.55 * mean_poly_iou + 0.45 * mask_iou
            else:
                gt_polys = [ln.polygon for _, _, ln in gt_lines if ln.polygon]
                pr_polys = [ln.polygon for _, _, ln in pr_lines if ln.polygon]
                mask_iou = _raster_mask_iou(gt_polys, pr_polys)
                mean_poly_iou = (sum(m[2] for m in matches) / denom) if denom > 0 else 0.0
                geom_reward = 0.55 * mean_poly_iou + 0.45 * mask_iou

        # Grouping & attributes
        grp_reward = _grouping_f1(matches, gt_lines, pr_lines) if task.output_format in ("json_canonical", "json_blocks") else 0.0
        has_attrs = (
            task.output_format == "json_canonical"
            or task.output_format == "json_blocks"
            or (
                task.output_format in ("json_dynamic", "json_schema_strict")
                and task.dynamic_spec is not None
                and bool(task.dynamic_spec.extra_fields)
            )
        )
        allowed_attrs = (
            {"type"} if task.output_format == "json_blocks"
            else (
                set(task.dynamic_spec.extra_fields)
                if (task.output_format in ("json_dynamic", "json_schema_strict") and task.dynamic_spec)
                else None
            )
        )
        attr_reward = self._score_attributes(matches, gt_lines, pr_lines, gt_ann, pred_ann, allowed_attrs=allowed_attrs) if has_attrs else 0.0

        # Task-appropriate weighting
        if not pr_lines:
            base_total = 0.0
        elif task.output_format == "json_canonical":
            base_total = 0.10 * schema_fmt_r + 0.35 * text_reward + 0.30 * geom_reward + 0.10 * grp_reward + 0.15 * attr_reward
        elif task.output_format == "json_schema_strict":
            if has_geom and has_attrs:
                base_total = 0.20 * schema_fmt_r + 0.35 * text_reward + 0.35 * geom_reward + 0.10 * attr_reward
            elif has_geom:
                base_total = 0.20 * schema_fmt_r + 0.40 * text_reward + 0.40 * geom_reward
            else:
                base_total = 0.20 * schema_fmt_r + 0.80 * text_reward
        elif has_geom and has_attrs:
            base_total = 0.12 * schema_fmt_r + 0.43 * text_reward + 0.35 * geom_reward + 0.10 * attr_reward
        elif has_geom:
            base_total = 0.15 * schema_fmt_r + 0.45 * text_reward + 0.40 * geom_reward
        elif has_attrs:
            base_total = 0.15 * schema_fmt_r + 0.70 * text_reward + 0.15 * attr_reward
        else:
            base_total = 0.15 * schema_fmt_r + 0.85 * text_reward

        t_bonus, t_det = _compute_grounded_tool_bonus(task, base_total, tool_calls_used, tool_history)
        total = max(0.0, min(1.0, base_total + t_bonus + len_pen))
        det: dict[str, Any] = {
            "page_sim": round(page_sim, 3),
            "recall_f1": round(recall_f1, 3),
            "mean_poly_iou": round(mean_poly_iou, 3),
            "mask_iou": round(mask_iou, 3),
            "gt_lines": len(gt_lines),
            "pred_lines": len(pr_lines),
            "schema_valid": (not schema_errors) if task.json_schema is not None else None,
            "repetition_loop": is_loop,
            **unit_det,
            **t_det,
        }
        if schema_errors:
            det["schema_errors"] = schema_errors[:5]
        return RewardBreakdown(
            total=total,
            format_reward=schema_fmt_r,
            text_reward=text_reward,
            geometry_reward=geom_reward,
            grouping_reward=grp_reward,
            attribute_reward=attr_reward,
            tool_bonus=t_bonus,
            length_penalty=len_pen,
            details=det,
        )

    def _score_attributes(
        self,
        matches: list[tuple[int, int, float, float]],
        gt_lines: list[tuple[int, Text, TextLine]],
        pr_lines: list[tuple[int, Text, TextLine]],
        gt_ann: OCRAnnotation,
        pr_ann: OCRAnnotation,
        allowed_attrs: set[str] | None = None,
    ) -> float:
        if gt_lines and not matches:
            return 0.0
        scores: list[float] = []
        for gi, pi, _, _ in matches:
            _, gobj, gln = gt_lines[gi]
            _, pobj, pln = pr_lines[pi]
            if gobj.type and (allowed_attrs is None or "type" in allowed_attrs):
                scores.append(1.0 if pobj.type == gobj.type else 0.0)
            if gobj.script and (allowed_attrs is None or "script" in allowed_attrs):
                scores.append(1.0 if pobj.script == gobj.script else 0.0)
            if gobj.language and (allowed_attrs is None or "language" in allowed_attrs):
                gl = gobj.language.split("-")[0].lower()
                pl = (pobj.language or "").split("-")[0].lower()
                scores.append(1.0 if gl == pl else 0.0)
            gcols = gobj.effective_line_colors(gln)
            pcols = pobj.effective_line_colors(pln)
            if gcols and (allowed_attrs is None or "colors" in allowed_attrs):
                scores.append(_hex_color_sim(gcols[0], pcols[0]) if pcols else 0.0)

        if allowed_attrs is None:
            gt_ill = sum(1 for _, _, ln in gt_ann.all_lines(include_illegible_empty=True) if ln.illegible)
            pr_ill = sum(1 for _, _, ln in pr_ann.all_lines(include_illegible_empty=True) if ln.illegible)
            if pr_ill > gt_ill + 2:
                scores.append(max(0.0, 1.0 - 0.15 * (pr_ill - gt_ill)))

        return (sum(scores) / len(scores)) if scores else 1.0

    def _score_vqa(
        self,
        task: TaskSpec,
        prediction: str,
        tool_calls_used: int,
        tool_history: list[ToolCallRecord] | None,
        len_pen: float,
        is_loop: bool,
    ) -> RewardBreakdown:
        vqa = task.target_vqa or {}
        kind = vqa.get("kind", "text")
        ans = str(vqa.get("answer", ""))
        pred = _norm_str(prediction)
        pred_clean = pred.strip(" \"'`.,")

        r = 0.0
        fmt_r = 1.0 if pred_clean else 0.0
        geom_r = 0.0
        extra_det: dict[str, Any] = {}

        if kind == "yes_no":
            low = pred_clean.lower()
            if low.startswith("yes"):
                r = 1.0 if ans.lower() == "yes" else 0.0
            elif low.startswith("no"):
                r = 1.0 if ans.lower() == "no" else 0.0

        elif kind == "int":
            m = re.search(r"-?\d+", pred_clean)
            if m:
                val = int(m.group(0))
                target_int = int(ans)
                tol = int(vqa.get("tol", 0))
                if val == target_int:
                    r = 1.0
                elif abs(val - target_int) <= tol:
                    r = 0.6

        elif kind == "float":
            cleaned_num = pred_clean.replace(",", "")
            m = re.search(r"-?\d+(?:\.\d+)?", cleaned_num)
            if m:
                val = float(m.group(0))
                target_f = float(vqa.get("answer_float", ans))
                tol = float(vqa.get("tol", 0.01))
                if abs(val - target_f) <= max(tol, 1e-4):
                    r = 1.0
                elif abs(target_f) > 1e-6 and abs(val - target_f) / abs(target_f) <= 0.02:
                    r = 0.7

        elif kind == "exact_ci":
            r = 1.0 if pred_clean.lower() == ans.lower() else (0.5 if pred_clean.lower().split("-")[0] == ans.lower().split("-")[0] else 0.0)

        elif kind == "color":
            m = re.search(r"#[0-9A-Fa-f]{6}", pred_clean)
            if m:
                r = _hex_color_sim(m.group(0), ans)
            else:
                fam = str(vqa.get("family", "")).lower()
                r = 0.85 if fam and fam in pred_clean.lower() else 0.0

        elif kind == "unanswerable":
            low = pred_clean.lower()
            abst_phrases = ("unanswerable", "not present", "not visible", "not shown", "not found", "cannot be determined", "none", "n/a")
            r = 1.0 if any(p in low for p in abst_phrases) and len(low) <= 60 else 0.0

        elif kind == "unanswerable_json":
            try:
                d = parse_json_lenient(prediction)
                if isinstance(d, dict) and "answerable" in d:
                    exp_ans = bool(vqa.get("answerable", False))
                    pr_ans = d.get("answerable")
                    ans_val = d.get("answer")
                    if not exp_ans:
                        r = 1.0 if (pr_ans is False and (ans_val is None or str(ans_val).strip() == "")) else 0.0
                    else:
                        if pr_ans is True and ans_val is not None and str(ans_val).strip():
                            pv = _norm_str(str(ans_val))
                            av = _norm_str(ans)
                            r = max(_text_sim(pv, av), _text_sim(pv.strip(" \"'`.,"), av.strip(" \"'`.,")))
                        else:
                            r = 0.0
                else:
                    fmt_r = 0.0
            except Exception:
                fmt_r = 0.0

        elif kind == "grounded":
            try:
                d = parse_json_lenient(prediction)
                if isinstance(d, dict) and "answer" in d and "evidence_box" in d:
                    pred_ans_raw = _norm_str(str(d.get("answer") or ""))
                    pred_ans = pred_ans_raw.strip(" \"'`.,")
                    ak = vqa.get("answer_kind", "text")
                    if ak == "color":
                        m = re.search(r"#[0-9A-Fa-f]{6}", pred_ans)
                        ans_r = _hex_color_sim(m.group(0), ans) if m else (0.85 if str(vqa.get("family", "")).lower() in pred_ans.lower() else 0.0)
                    else:
                        ans_raw = _norm_str(ans)
                        ans_r = max(_text_sim(pred_ans_raw, ans_raw), _text_sim(pred_ans, ans_raw.strip(" \"'`.,")))

                    raw_box = d.get("evidence_box")
                    gt_bb = tuple(float(v) for v in vqa["evidence_box_norm100"])
                    if isinstance(raw_box, list) and len(raw_box) == 4 and all(isinstance(v, (int, float)) for v in raw_box):
                        # Prompt always specifies evidence_box in normalized [0, 1000]
                        px0, py0, px1, py1 = [max(0.0, min(100.0, float(v) / 10.0)) for v in raw_box]
                        if px1 < px0:
                            px0, px1 = px1, px0
                        if py1 < py0:
                            py0, py1 = py1, py0
                        geom_r = bbox_iou((px0, py0, px1, py1), gt_bb)  # type: ignore[arg-type]
                    else:
                        geom_r = 0.0

                    # Smooth joint provenance score: rewards both answer accuracy and localization
                    # while giving extra synergy when both are strong (no hard cliff)
                    r = 0.50 * ans_r + 0.35 * geom_r + 0.15 * math.sqrt(max(0.0, ans_r * geom_r))
                    extra_det = {"answer_score": round(ans_r, 3), "evidence_iou": round(geom_r, 3)}
                else:
                    fmt_r = 0.0
            except Exception:
                fmt_r = 0.0

        elif kind == "table_relations":
            try:
                d = parse_json_lenient(prediction)
                rels_pr = d.get("relations") if isinstance(d, dict) else None
                rels_gt: list[dict[str, str]] = vqa.get("relations") or []
                if isinstance(rels_pr, list) and rels_gt:
                    used = set()
                    hits = 0.0
                    for g in rels_gt:
                        best_j, best_s = -1, 0.0
                        for j, p in enumerate(rels_pr):
                            if j in used or not isinstance(p, dict):
                                continue
                            sr = _text_sim(str(g.get("row", "")), str(p.get("row", "")))
                            sc = _text_sim(str(g.get("col", "")), str(p.get("col", "")))
                            sv = _text_sim(str(g.get("value", "")), str(p.get("value", "")))
                            s = 0.30 * sr + 0.30 * sc + 0.40 * sv
                            if s > best_s:
                                best_s, best_j = s, j
                        if best_j >= 0 and best_s >= 0.65:
                            used.add(best_j)
                            hits += best_s
                    prec = hits / len(rels_pr) if rels_pr else 0.0
                    rec = hits / len(rels_gt) if rels_gt else 0.0
                    r = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
                    extra_det = {"table_rel_f1": round(r, 3), "gt_rels": len(rels_gt), "pred_rels": len(rels_pr)}
                else:
                    fmt_r = 0.0
            except Exception:
                fmt_r = 0.0

        elif kind == "verify_correct":
            try:
                d = parse_json_lenient(prediction)
                if isinstance(d, dict) and "status" in d and "corrected_text" in d:
                    exp_status = str(vqa.get("status", "corrected")).lower()
                    pr_status = str(d.get("status") or "").strip().lower()
                    status_ok = 1.0 if pr_status == exp_status else 0.0
                    clean_txt = str(vqa.get("clean_text") or "")
                    draft_txt = str(vqa.get("draft_text") or "")
                    pr_txt = str(d.get("corrected_text") or "")
                    final_sim = _text_sim(pr_txt, clean_txt)
                    if exp_status == "exact":
                        r = 0.35 * status_ok + 0.65 * final_sim
                    else:
                        # Score by relative error reduction over the noisy draft so echoing the draft
                        # with status="corrected" cannot farm ~0.78 without actually fixing errors.
                        draft_sim = _text_sim(draft_txt, clean_txt)
                        draft_err = max(1e-6, 1.0 - draft_sim)
                        final_err = max(0.0, 1.0 - final_sim)
                        err_reduction = max(0.0, min(1.0, (draft_err - final_err) / draft_err))
                        r = 0.15 * status_ok + 0.65 * err_reduction + (0.20 * final_sim if err_reduction > 1e-4 else 0.0)
                    extra_det = {"status_ok": bool(status_ok), "final_sim": round(final_sim, 3)}
                else:
                    fmt_r = 0.0
            except Exception:
                fmt_r = 0.0

        elif kind == "orientation_diagnose":
            try:
                d = parse_json_lenient(prediction)
                if isinstance(d, dict) and "orientation" in d and "text" in d:
                    exp_ori = str(vqa.get("orientation") or "").lower()
                    pr_ori = str(d.get("orientation") or "").strip().lower()
                    ori_ok = 1.0 if pr_ori == exp_ori else 0.0
                    txt_sim = _text_sim(str(d.get("text") or ""), str(vqa.get("text") or ""))
                    r = 0.40 * ori_ok + 0.60 * txt_sim
                    extra_det = {"orientation_ok": bool(ori_ok), "text_sim": round(txt_sim, 3)}
                else:
                    fmt_r = 0.0
            except Exception:
                fmt_r = 0.0

        else:
            ans_norm = _norm_str(ans)
            r = max(_text_sim(pred, ans_norm), _text_sim(pred_clean, ans_norm.strip(" \"'`.,")))

        t_bonus, t_det = _compute_grounded_tool_bonus(task, r, tool_calls_used, tool_history)
        total = max(0.0, min(1.0, r + t_bonus + len_pen))
        return RewardBreakdown(
            total=total,
            format_reward=fmt_r,
            geometry_reward=geom_r,
            vqa_reward=r,
            tool_bonus=t_bonus,
            length_penalty=len_pen,
            details={
                "vqa_kind": kind,
                "expected": ans[:120],
                "predicted": pred_clean[:120],
                "repetition_loop": is_loop,
                **extra_det,
                **t_det,
            },
        )
