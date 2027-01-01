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
    base_total: float = 0.0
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
            "base_total": round(self.base_total, 4),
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


_MD_TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$")
_MD_HEADING_RE = re.compile(r"^\s*#{1,6}\s+")
_MD_EMPH_RE = re.compile(r"(\*\*|__|\*|_|~~|`)")


def _strip_markdown_syntax(s: str) -> str:
    """Normalize standard Markdown syntax (tables, bold/italic, headings) so valid Markdown isn't penalized vs house rendering."""
    out_lines: list[str] = []
    for raw in (s or "").splitlines():
        if _MD_TABLE_SEP_RE.match(raw):
            continue
        ln = _MD_HEADING_RE.sub("", raw)
        ln = ln.replace("|", " ")
        ln = _MD_EMPH_RE.sub("", ln)
        ln = ln.strip()
        if ln:
            out_lines.append(ln)
    return "\n".join(out_lines)


_TOKEN_RE = re.compile(r"\w+|[^\w\s]")


def _fast_long_char_ratio(sa: str, sb: str, la: int, lb: int) -> float:
    """Fast token-anchored char-level similarity for long (>4000 char) texts."""
    ta = _TOKEN_RE.findall(sa)
    tb = _TOKEN_RE.findall(sb)
    if not ta or not tb:
        return 0.0
    sm = SequenceMatcher(None, ta, tb, autojunk=False)
    matched = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            matched += sum(len(t) for t in ta[i1:i2])
        elif tag == "replace":
            sub_a = "".join(ta[i1:i2])
            sub_b = "".join(tb[j1:j2])
            if not sub_a or not sub_b:
                continue
            if max(len(sub_a), len(sub_b)) <= 2000:
                matched += sum(
                    blk.size
                    for blk in SequenceMatcher(None, sub_a, sub_b, autojunk=False).get_matching_blocks()
                )
            else:
                step = 1000
                for off in range(0, min(len(sub_a), len(sub_b)), step):
                    ca = sub_a[off : off + step]
                    cb = sub_b[off : off + step]
                    matched += sum(
                        blk.size
                        for blk in SequenceMatcher(None, ca, cb, autojunk=False).get_matching_blocks()
                    )
    denom = la + lb
    return min(1.0, (2.0 * matched) / denom) if denom > 0 else 1.0


def _text_sim(a: str, b: str) -> float:
    na, nb = _norm_compact(a), _norm_compact(b)
    if not na and not nb:
        return 1.0
    if not na or not nb:
        return 0.0
    sa, sb = _norm_str(a), _norm_str(b)
    if na == nb:
        if sa == sb:
            return 1.0
        exact_sim = (
            SequenceMatcher(None, sa.split(" "), sb.split(" "), autojunk=False).ratio()
            if max(len(sa), len(sb)) > 4000
            else SequenceMatcher(None, sa, sb, autojunk=False).ratio()
        )
        return 0.85 + 0.15 * exact_sim
    if max(len(na), len(nb)) > 4000:
        compact_sim = _fast_long_char_ratio(sa.lower(), sb.lower(), len(na), len(nb))
    else:
        compact_sim = SequenceMatcher(None, na, nb, autojunk=False).ratio()
    exact_sim = (
        SequenceMatcher(None, sa.split(" "), sb.split(" "), autojunk=False).ratio()
        if max(len(sa), len(sb)) > 4000
        else SequenceMatcher(None, sa, sb, autojunk=False).ratio()
    )
    return 0.85 * compact_sim + 0.15 * exact_sim


def _hex_color_sim(c1: str, c2: str) -> float:
    """Perceptual RGB-weighted color similarity in [0, 1] with tight falloff so constant #808080 cannot farm ~0.5."""
    try:
        h1, h2 = c1.lstrip("#"), c2.lstrip("#")
        r1, g1, b1 = int(h1[0:2], 16), int(h1[2:4], 16), int(h1[4:6], 16)
        r2, g2, b2 = int(h2[0:2], 16), int(h2[2:4], 16), int(h2[4:6], 16)
        rmean = 0.5 * (r1 + r2)
        dr, dg, db = r1 - r2, g1 - g2, b1 - b2
        dist = math.sqrt((2 + rmean / 256) * dr * dr + 4 * dg * dg + (2 + (255 - rmean) / 256) * db * db)
        return max(0.0, 1.0 - dist / 350.0)
    except Exception:
        return 0.0


def _raster_mask_iou(
    gt_polys: list[list[Point]],
    pr_polys: list[list[Point]],
    grid: int = 1000,
    use_bbox_only: bool = False,
) -> float:
    """Fast high-resolution (0.1%) scanline-interval mask IoU over polygons (or bboxes when use_bbox_only=True)."""
    if not gt_polys and not pr_polys:
        return 1.0
    if not gt_polys or not pr_polys:
        return 0.0

    def _collect_rows(polys: list[list[Point]]) -> dict[int, list[tuple[int, int]]]:
        rows: dict[int, list[tuple[int, int]]] = {}
        scale = grid / 100.0
        for poly in polys:
            if not poly:
                continue
            if use_bbox_only or len(poly) < 3:
                bb = polygon_to_bbox(poly)
                if not bb:
                    continue
                x0 = max(0, min(grid, int(round(bb[0] * scale))))
                x1 = max(x0 + 1, min(grid, int(round(bb[2] * scale))))
                y0 = max(0, min(grid, int(round(bb[1] * scale))))
                y1 = max(y0 + 1, min(grid, int(round(bb[3] * scale))))
                for y in range(y0, y1):
                    rows.setdefault(y, []).append((x0, x1))
                continue
            pts = [(float(p.x) * scale, float(p.y) * scale) for p in poly]
            ys = [p[1] for p in pts]
            y_min = max(0, int(math.floor(min(ys))))
            y_max = min(grid, int(math.ceil(max(ys))))
            if y_max <= y_min:
                y_max = min(grid, y_min + 1)
            n = len(pts)
            for y in range(y_min, y_max):
                yc = y + 0.5
                xs: list[float] = []
                for i in range(n):
                    x1p, y1p = pts[i]
                    x2p, y2p = pts[(i + 1) % n]
                    if (y1p <= yc < y2p) or (y2p <= yc < y1p):
                        t = (yc - y1p) / (y2p - y1p)
                        xs.append(x1p + t * (x2p - x1p))
                if len(xs) >= 2:
                    xs.sort()
                    for k in range(0, len(xs) - 1, 2):
                        xa = max(0, min(grid, int(round(xs[k]))))
                        xb = max(xa + 1, min(grid, int(round(xs[k + 1]))))
                        rows.setdefault(y, []).append((xa, xb))
        merged: dict[int, list[tuple[int, int]]] = {}
        for y, segs in rows.items():
            segs.sort()
            cur_s, cur_e = segs[0]
            out: list[tuple[int, int]] = []
            for s, e in segs[1:]:
                if s <= cur_e:
                    if e > cur_e:
                        cur_e = e
                else:
                    out.append((cur_s, cur_e))
                    cur_s, cur_e = s, e
            out.append((cur_s, cur_e))
            merged[y] = out
        return merged

    ga = _collect_rows(gt_polys)
    gb = _collect_rows(pr_polys)
    area_a = sum(e - s for segs in ga.values() for s, e in segs)
    area_b = sum(e - s for segs in gb.values() for s, e in segs)
    inter = 0
    for y, segs_a in ga.items():
        segs_b = gb.get(y)
        if not segs_b:
            continue
        i = j = 0
        while i < len(segs_a) and j < len(segs_b):
            s = max(segs_a[i][0], segs_b[j][0])
            e = min(segs_a[i][1], segs_b[j][1])
            if e > s:
                inter += e - s
            if segs_a[i][1] < segs_b[j][1]:
                i += 1
            else:
                j += 1
    union = area_a + area_b - inter
    return 1.0 if union == 0 else inter / union


def _boxes_intersect(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def _char_hist(s: str) -> dict[str, int]:
    h: dict[str, int] = {}
    for ch in s:
        h[ch] = h.get(ch, 0) + 1
    return h


def _multiset_upper_bound(h1: dict[str, int], l1: int, h2: dict[str, int], l2: int) -> float:
    """Exact mathematical upper bound on SequenceMatcher.ratio() via character multiset overlap."""
    tot = l1 + l2
    if tot == 0:
        return 1.0
    if len(h1) > len(h2):
        h1, h2 = h2, h1
    ov = 0
    for ch, c1 in h1.items():
        c2 = h2.get(ch)
        if c2:
            ov += c1 if c1 < c2 else c2
    return (2.0 * ov) / tot


def _text_sim_pre(
    na: str, sa: str, ha: dict[str, int],
    nb: str, sb: str, hb: dict[str, int],
    min_thresh: float = 0.0,
) -> float:
    la, lb = len(na), len(nb)
    if la == 0 and lb == 0:
        return 1.0
    if la == 0 or lb == 0:
        return 0.0
    if na == nb:
        if sa == sb:
            return 1.0
        exact_sim = SequenceMatcher(None, sa, sb, autojunk=False).ratio()
        return 0.85 + 0.15 * exact_sim
    if min_thresh > 0.0:
        # Length upper bound: exact_sim <= 1.0, so total <= 0.85 * ub + 0.15
        len_ub = (2.0 * (la if la < lb else lb)) / (la + lb)
        if 0.85 * len_ub + 0.15 < min_thresh:
            return 0.0
        ms_ub = _multiset_upper_bound(ha, la, hb, lb)
        if 0.85 * ms_ub + 0.15 < min_thresh:
            return 0.0
    compact_sim = SequenceMatcher(None, na, nb, autojunk=False).ratio()
    if min_thresh > 0.0 and 0.85 * compact_sim + 0.15 < min_thresh:
        return 0.85 * compact_sim
    exact_sim = SequenceMatcher(None, sa, sb, autojunk=False).ratio()
    return 0.85 * compact_sim + 0.15 * exact_sim


def _bigram_set(s: str) -> set[str]:
    if len(s) < 2:
        return set()
    return {s[i : i + 2] for i in range(len(s) - 1)}


def _greedy_match_lines(
    gt_lines: list[tuple[int, Text, TextLine]],
    pr_lines: list[tuple[int, Text, TextLine]],
    use_bbox_only: bool = False,
) -> list[tuple[int, int, float, float]]:
    gt_pre = []
    for _, _, gl in gt_lines:
        na = _norm_compact(gl.text)
        gt_pre.append((
            na,
            _norm_str(gl.text),
            _char_hist(na),
            _bigram_set(na),
            polygon_to_bbox(gl.polygon) if gl.polygon else None,
            gl.polygon,
        ))
    pr_pre = []
    for _, _, pl in pr_lines:
        na = _norm_compact(pl.text)
        pr_pre.append((
            na,
            _norm_str(pl.text),
            _char_hist(na),
            _bigram_set(na),
            polygon_to_bbox(pl.polygon) if pl.polygon else None,
            pl.polygon,
        ))

    used_g: set[int] = set()
    used_p: set[int] = set()
    matches: list[tuple[int, int, float, float]] = []

    # Pass 1 (fast): match high-confidence exact-text OR spatial-overlap (biou >= 0.50) pairs first
    # so dense 300-line pages with minor OCR typos don't spend O(N^2) fuzzy calls on matched lines.
    p_by_na: dict[str, list[int]] = {}
    for pi, (pna, *_) in enumerate(pr_pre):
        if pna:
            p_by_na.setdefault(pna, []).append(pi)

    has_pred_polys = any(p[4] is not None for p in pr_pre)
    fast_cands: list[tuple[float, int, int, float, float]] = []
    seen_fast: set[tuple[int, int]] = set()
    for gi, (gna, gsa, gha, gbg, gbb, gpoly) in enumerate(gt_pre):
        if gpoly and gbb and has_pred_polys:
            gx0, gy0, gx1, gy1 = gbb
            for pi, (pna, psa, pha, pbg, pbb, ppoly) in enumerate(pr_pre):
                if not pbb or pbb[2] <= gx0 or pbb[0] >= gx1 or pbb[3] <= gy0 or pbb[1] >= gy1:
                    continue
                biou = bbox_iou(gbb, pbb)
                if biou >= 0.50:
                    iou = biou if use_bbox_only else polygon_iou(gpoly, ppoly)
                    if iou >= 0.50:
                        ts = 1.0 if gsa == psa else _text_sim_pre(gna, gsa, gha, pna, psa, pha)
                        if ts >= 0.50:
                            fast_cands.append((0.65 * iou + 0.35 * ts, gi, pi, iou, ts))
                            seen_fast.add((gi, pi))
        else:
            for pi in p_by_na.get(gna, ()):
                pna, psa, pha, pbg, pbb, ppoly = pr_pre[pi]
                ts = 1.0 if gsa == psa else _text_sim_pre(gna, gsa, gha, pna, psa, pha)
                # Tiny proximity tie-breaker preserves reading order for identical lines
                prox = 1e-6 / (1.0 + abs(gi - pi))
                fast_cands.append((ts + prox, gi, pi, 0.0, ts))
                seen_fast.add((gi, pi))
    fast_cands.sort(key=lambda x: -x[0])
    for _, gi, pi, iou, ts in fast_cands:
        if gi in used_g or pi in used_p:
            continue
        used_g.add(gi)
        used_p.add(pi)
        matches.append((gi, pi, iou, ts))

    rem_g = [gi for gi in range(len(gt_pre)) if gi not in used_g]
    rem_p = [pi for pi in range(len(pr_pre)) if pi not in used_p]
    if not rem_g or not rem_p:
        return matches

    # Pass 2: full fuzzy + spatial matching on remaining unmatched lines
    candidates: list[tuple[float, int, int, float, float]] = []
    for gi in rem_g:
        gna, gsa, gha, gbg, gbb, gpoly = gt_pre[gi]
        for pi in rem_p:
            pna, psa, pha, pbg, pbb, ppoly = pr_pre[pi]
            if gpoly and ppoly:
                biou = bbox_iou(gbb, pbb)
                if biou >= 0.10:
                    iou = biou if use_bbox_only else polygon_iou(gpoly, ppoly)
                    ts = _text_sim_pre(gna, gsa, gha, pna, psa, pha, min_thresh=0.0)
                    if iou >= 0.10 or ts >= 0.60:
                        candidates.append((0.65 * iou + 0.35 * ts, gi, pi, iou, ts))
                else:
                    if gna != pna and len(gna) >= 8 and len(pna) >= 8:
                        bg_tot = len(gbg) + len(pbg)
                        if bg_tot > 0 and (2.0 * len(gbg & pbg)) / bg_tot < 0.25:
                            continue
                    ts = _text_sim_pre(gna, gsa, gha, pna, psa, pha, min_thresh=0.60)
                    if ts >= 0.60:
                        iou = biou if use_bbox_only else (polygon_iou(gpoly, ppoly) if biou > 0.0 else 0.0)
                        candidates.append((0.65 * iou + 0.35 * ts, gi, pi, iou, ts))
            else:
                if gna != pna and len(gna) >= 10 and len(pna) >= 10:
                    bg_tot = len(gbg) + len(pbg)
                    if bg_tot > 0 and (2.0 * len(gbg & pbg)) / bg_tot < 0.18:
                        continue
                ts = _text_sim_pre(gna, gsa, gha, pna, psa, pha, min_thresh=0.35)
                if ts >= 0.35:
                    candidates.append((ts, gi, pi, 0.0, ts))

    candidates.sort(key=lambda x: -x[0])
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
    """Evaluate olmOCR-2 style present / absent / order assertions.

    Absent-decoy credit is gated on present-test recall so trivial junk answers
    (like "x") cannot harvest free points from absent decoys.
    """
    pred_compact = _norm_compact(prediction)
    present_list: list[str] = unit_tests.get("present") or []
    absent_list: list[str] = unit_tests.get("absent") or []
    order_list: list[list[str]] = unit_tests.get("order") or []

    total = 0
    pres_ok = 0
    for p in present_list:
        total += 1
        pc = _norm_compact(p)
        if pc and pc in pred_compact:
            pres_ok += 1

    abs_ok = 0
    for a in absent_list:
        total += 1
        ac = _norm_compact(a)
        if ac not in pred_compact:
            abs_ok += 1

    ord_ok = 0
    for pair in order_list:
        if len(pair) != 2:
            continue
        total += 1
        pa, pb = _norm_compact(pair[0]), _norm_compact(pair[1])
        ia, ib = pred_compact.find(pa), pred_compact.find(pb)
        if ia >= 0 and ib >= 0 and ia < ib:
            ord_ok += 1

    present_recall = (pres_ok / len(present_list)) if present_list else (1.0 if pred_compact else 0.0)
    effective_passed = float(pres_ok + ord_ok) + float(abs_ok) * present_recall
    score = (effective_passed / total) if total > 0 else 1.0
    return score, {
        "unit_tests_passed": round(effective_passed, 3),
        "unit_tests_total": total,
        "present_passed": pres_ok,
        "absent_passed": abs_ok,
        "order_passed": ord_ok,
    }


def _unmap_box_from_view(
    box: tuple[float, float, float, float],
    orient_mat: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    """Map a [0, 100] box from the active rotated/flipped view back to the initial task frame via M^T."""
    if orient_mat == (1.0, 0.0, 0.0, 1.0):
        return box
    m00, m01, m10, m11 = orient_mat
    x0, y0, x1, y1 = box
    pts: list[tuple[float, float]] = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    # Forward maps centered (x-50, y-50) -> M @ (x-50, y-50); orthogonal inverse is M^T
    inv_pts = [
        (
            50.0 + m00 * (u - 50.0) + m10 * (v - 50.0),
            50.0 + m01 * (u - 50.0) + m11 * (v - 50.0),
        )
        for u, v in pts
    ]
    xs = [max(0.0, min(100.0, p[0])) for p in inv_pts]
    ys = [max(0.0, min(100.0, p[1])) for p in inv_pts]
    return (min(xs), min(ys), max(xs), max(ys))


def _target_undo_orient_mat(image_transform: str | None) -> tuple[float, float, float, float] | None:
    if not image_transform:
        return None
    from .tools import flip_orient_mat, rot_orient_mat

    if image_transform == "rot90":
        return rot_orient_mat(270.0)
    if image_transform == "rot180":
        return rot_orient_mat(180.0)
    if image_transform == "rot270":
        return rot_orient_mat(90.0)
    if image_transform == "mirror_h":
        return flip_orient_mat("horizontal")
    return None


def _compute_grounded_tool_bonus(
    task: TaskSpec,
    base_quality: float,
    tool_calls_used: int,
    tool_history: list[ToolCallRecord] | None,
) -> tuple[float, dict[str, Any]]:
    """
    Outcome-pure tool hygiene accounting (penalties only, zero positive tool bonuses):
      - No positive tool bonuses (eliminates placebo tool farming).
      - Failed calls (-0.03), duplicate calls (-0.04), empty crops (-0.015), and excessive/spam
        calls incur penalties.
      - Exact O(2) cumulative orientation tracking: compositions of rotate_view and flip_view
        (including dihedral equivalences like rotate_view(180) + flip_view('vertical') == mirror_h)
        compose properly, and subsequent crop boxes are unmapped via M^T before spatial checks.
      - Auxiliary tools (enhance_view, grid_overlay, draw_ruler, mask_region) are capped at
        1 free call per tool type (max 2 total) so repeated aux spam is penalized.
    """
    if tool_calls_used <= 0 and not tool_history:
        return 0.0, {}

    hist = tool_history or []
    n_calls = len(hist) if hist else tool_calls_used
    penalty = 0.0
    if n_calls > 8:
        penalty -= 0.05 * (n_calls - 8)

    if not hist:
        return round(penalty, 4), {"tool_calls": n_calls}

    from .tools import compose_orient_mat, flip_orient_mat, rot_orient_mat

    # Build target spatial boxes (evidence/region preferred, else all GT line boxes)
    target_boxes: list[tuple[float, float, float, float]] = []
    if task.metadata.get("evidence_box_norm100"):
        b = task.metadata["evidence_box_norm100"]
        target_boxes.append((float(b[0]), float(b[1]), float(b[2]), float(b[3])))
    elif task.metadata.get("evidence_boxes_norm100"):
        for b in task.metadata["evidence_boxes_norm100"]:
            if isinstance(b, (list, tuple)) and len(b) == 4:
                target_boxes.append((float(b[0]), float(b[1]), float(b[2]), float(b[3])))
    elif task.metadata.get("region_norm100"):
        b = task.metadata["region_norm100"]
        target_boxes.append((float(b[0]), float(b[1]), float(b[2]), float(b[3])))
    elif task.target_annotation:
        for _, _, ln in task.target_annotation.all_lines():
            bb = polygon_to_bbox(ln.polygon)
            if bb:
                target_boxes.append(bb)
    elif task.metadata.get("gt_boxes_norm100"):
        for b in task.metadata["gt_boxes_norm100"]:
            if isinstance(b, (list, tuple)) and len(b) == 4:
                target_boxes.append((float(b[0]), float(b[1]), float(b[2]), float(b[3])))

    page_text_boxes: list[tuple[float, float, float, float]] = list(target_boxes)
    if task.metadata.get("gt_boxes_norm100"):
        for b in task.metadata["gt_boxes_norm100"]:
            if isinstance(b, (list, tuple)) and len(b) == 4:
                page_text_boxes.append((float(b[0]), float(b[1]), float(b[2]), float(b[3])))

    grounded_hits = 0
    search_text_crops = 0
    aux_useful = 0
    aux_per_tool: dict[str, int] = {}
    empty_crops = 0
    dup_calls = 0
    failed_calls = 0
    fixed_orientation = False
    orient_steps_used = 0
    orient_mat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 1.0)
    target_mat = _target_undo_orient_mat(task.image_transform)
    cos_tol = 2.0 * math.cos(math.radians(15.0))

    def _matches_target(cur: tuple[float, float, float, float], tgt: tuple[float, float, float, float]) -> bool:
        det_cur = cur[0] * cur[3] - cur[1] * cur[2]
        det_tgt = tgt[0] * tgt[3] - tgt[1] * tgt[2]
        if det_cur * det_tgt <= 0.0:
            return False
        tr = cur[0] * tgt[0] + cur[1] * tgt[1] + cur[2] * tgt[2] + cur[3] * tgt[3]
        return tr >= cos_tol

    for rec in hist:
        if not rec.ok:
            failed_calls += 1
            penalty -= 0.03
            continue
        if rec.is_duplicate:
            dup_calls += 1
            penalty -= 0.04
            continue

        # Track cumulative O(2) orientation state
        if rec.name == "reset_view":
            orient_mat = (1.0, 0.0, 0.0, 1.0)
            continue
        if rec.name == "rotate_view":
            ang = float(rec.arguments.get("angle_deg", 0.0))
            orient_mat = compose_orient_mat(rot_orient_mat(ang), orient_mat)
            if target_mat is not None:
                if not fixed_orientation:
                    orient_steps_used += 1
                    if _matches_target(orient_mat, target_mat):
                        fixed_orientation = True
                continue
        if rec.name == "flip_view":
            direction = str(rec.arguments.get("direction", "horizontal")).lower()
            if direction != "vertical":
                direction = "horizontal"
            orient_mat = compose_orient_mat(flip_orient_mat(direction), orient_mat)
            if target_mat is not None:
                if not fixed_orientation:
                    orient_steps_used += 1
                    if _matches_target(orient_mat, target_mat):
                        fixed_orientation = True
                continue

        # Check spatial box grounding (unmap box from active rotated/flipped view back to task frame)
        if rec.box_norm100 is not None and rec.name != "mask_region" and (target_boxes or page_text_boxes):
            unmapped_box = _unmap_box_from_view(rec.box_norm100, orient_mat)
            if any(_boxes_intersect(unmapped_box, tb) for tb in target_boxes):
                grounded_hits += 1
            elif any(_boxes_intersect(unmapped_box, pb) for pb in page_text_boxes):
                if search_text_crops < 2:
                    search_text_crops += 1
            else:
                empty_crops += 1
                penalty -= 0.015
        elif rec.name in ("draw_ruler", "grid_overlay", "enhance_view", "mask_region"):
            # Cap free aux calls to 1 per tool type and 2 total so repeated aux spam incurs step penalty
            cnt_this = aux_per_tool.get(rec.name, 0)
            if cnt_this < 1 and aux_useful < 2:
                aux_per_tool[rec.name] = cnt_this + 1
                aux_useful += 1

    # Gentle step-efficiency penalty for ungrounded/unnecessary calls
    useful_calls = grounded_hits + search_text_crops + (orient_steps_used if fixed_orientation else 0) + aux_useful
    unnecessary_calls = max(0, n_calls - useful_calls - empty_crops - dup_calls - failed_calls)
    # Allow 1 exploratory call if nothing else was useful, except when all calls are ungrounded aux spam
    if useful_calls == 0 and unnecessary_calls > 0 and n_calls == 1:
        unnecessary_calls = 0
    if unnecessary_calls > 0:
        penalty -= min(0.06, 0.012 * unnecessary_calls)

    total_tool = round(penalty, 4)
    return total_tool, {
        "grounded_hits": grounded_hits,
        "empty_crops": empty_crops,
        "duplicate_calls": dup_calls,
        "failed_calls": failed_calls,
        "unnecessary_calls": unnecessary_calls,
        "fixed_orientation": fixed_orientation,
        "tool_credit_gated": 0.0,
        "tool_penalty": round(penalty, 4),
    }


_COLOR_FAMILY_ALIASES: dict[str, str] = {
    "black": "black",
    "white": "white",
    "gray": "gray",
    "grey": "gray",
    "red": "red",
    "orange": "orange",
    "yellow": "yellow",
    "green": "green",
    "blue": "blue",
    "purple": "purple",
    "violet": "purple",
    "pink": "pink",
    "magenta": "pink",
    "brown": "brown",
    "cyan": "cyan",
    "teal": "cyan",
}
_COLOR_WORD_RE = re.compile(r"\b(" + "|".join(_COLOR_FAMILY_ALIASES.keys()) + r")\b", re.IGNORECASE)
_HEX_RE = re.compile(r"#[0-9A-Fa-f]{6}")
_YES_NO_RE = re.compile(r"^(?:(?:the\s+)?answer\s+is\s+)?(yes|no)(?:\b|$)", re.IGNORECASE)
_ABSTENTION_EXACT_RE = re.compile(
    r"^(?:the answer is\s+)?(?:"
    r"unanswerable|none|n/?a|not\s+found|not\s+present|not\s+visible|not\s+shown|"
    r"not\s+applicable|not\s+in\s+(?:the\s+)?image|cannot\s+be\s+determined|can't\s+be\s+determined|"
    r"no\s+answer|impossible\s+to\s+determine"
    r")$",
    re.IGNORECASE,
)


def _score_color_answer(pred_clean: str, expected_hex: str, expected_family: str) -> float:
    """Score color VQA while blocking multi-color enumeration hedging and keeping same-family hex >= 0.85."""
    fam = _COLOR_FAMILY_ALIASES.get(
        (expected_family or "").strip().lower(),
        (expected_family or "").strip().lower(),
    )
    if not fam and expected_hex:
        fam = _COLOR_FAMILY_ALIASES.get(_color_family(expected_hex).lower(), _color_family(expected_hex).lower())
    hexes = list(dict.fromkeys(h.lower() for h in _HEX_RE.findall(pred_clean)))
    if hexes:
        if len(hexes) > 1:
            return 0.0
        hex_sim = _hex_color_sim(hexes[0], expected_hex)
        pred_fam = _COLOR_FAMILY_ALIASES.get(_color_family(hexes[0]).lower(), _color_family(hexes[0]).lower())
        if fam and pred_fam == fam:
            return 0.85 + 0.15 * hex_sim
        return hex_sim
    if not fam:
        return 0.0
    mentioned = {_COLOR_FAMILY_ALIASES[m.group(1).lower()] for m in _COLOR_WORD_RE.finditer(pred_clean)}
    if len(mentioned) == 1 and fam in mentioned:
        return 0.85
    return 0.0


def _score_verify_correct_local(draft_txt: str, clean_txt: str, pr_txt: str) -> tuple[float, float]:
    """Score edited lines locally so long pages don't create a 1-typo cliff while blocking draft echoing, hedging, and truncation."""
    final_sim = _text_sim(pr_txt, clean_txt)
    draft_compact = _norm_compact(draft_txt)
    clean_compact = _norm_compact(clean_txt)
    pr_compact = _norm_compact(pr_txt)
    # Echoing the draft with any whitespace/line-break reformatting must never earn edit credit
    if pr_compact == draft_compact:
        return 0.0, final_sim

    draft_lines = draft_txt.splitlines()
    clean_lines = clean_txt.splitlines()
    pr_lines = pr_txt.splitlines()
    len_diff = abs(len(pr_compact) - len(clean_compact))

    changed_indices = [
        i for i in range(min(len(draft_lines), len(clean_lines)))
        if _norm_compact(draft_lines[i]) != _norm_compact(clean_lines[i])
    ]
    if len(draft_lines) == len(clean_lines) and changed_indices:
        ref_line_len = max(
            8.0,
            sum(len(_norm_compact(clean_lines[i])) for i in changed_indices) / float(len(changed_indices)),
        )
        exp_delta: dict[str, int] = {}
        for idx in changed_indices:
            cc = _norm_compact(clean_lines[idx])
            dc = _norm_compact(draft_lines[idx])
            if cc != dc:
                exp_delta[cc] = exp_delta.get(cc, 0) + 1

        line_fixes: list[float] = []
        used_global_fallback = False
        for idx in changed_indices:
            d_ln = draft_lines[idx]
            c_ln = clean_lines[idx]
            d_comp = _norm_compact(d_ln)
            c_comp = _norm_compact(c_ln)
            d_err = max(1e-6, 1.0 - _text_sim(d_ln, c_ln))
            # Prefer aligned line index; if line breaks differ (e.g. space-unwrapped prediction),
            # require preserved total length and no extra candidate lines to block confusable hedging & truncation.
            if len(pr_lines) == len(clean_lines):
                p_sim = _text_sim(pr_lines[idx], c_ln)
            elif (
                c_comp
                and len_diff <= max(6.0, 0.45 * ref_line_len)
                and len(pr_lines) <= len(clean_lines)
                and pr_compact.count(c_comp) >= draft_compact.count(c_comp) + exp_delta.get(c_comp, 1)
                and (not d_comp or pr_compact.count(d_comp) < draft_compact.count(d_comp))
            ):
                p_sim = 1.0
            elif len(pr_lines) <= len(clean_lines) and len_diff <= max(8.0, 0.55 * ref_line_len):
                lo = max(0, idx - 3)
                hi = min(len(pr_lines), idx + 4)
                window = pr_lines[lo:hi]
                if window:
                    p_sim = max(_text_sim(pl, c_ln) for pl in window)
                else:
                    used_global_fallback = True
                    break
            else:
                used_global_fallback = True
                break
            p_err = max(0.0, 1.0 - p_sim)
            line_fixes.append(max(0.0, min(1.0, (d_err - p_err) / d_err)))

        if not used_global_fallback and line_fixes:
            edit_fix = sum(line_fixes) / len(line_fixes)
            if len_diff > 0.5 * ref_line_len:
                edit_fix *= max(0.0, 1.0 - (len_diff - 0.5 * ref_line_len) / ref_line_len)
            preserve_gate = min(1.0, max(0.0, (final_sim - 0.50) / 0.45))
            edit_fix *= preserve_gate
            return edit_fix, final_sim

    draft_sim = _text_sim(draft_txt, clean_txt)
    draft_err = max(1e-6, 1.0 - draft_sim)
    final_err = max(0.0, 1.0 - final_sim)
    err_reduction = max(0.0, min(1.0, (draft_err - final_err) / draft_err))
    return err_reduction, final_sim


def _reference_text_for_loop_check(task: TaskSpec) -> str:
    if task.target_text:
        return task.target_text
    if task.target_annotation is not None:
        return "\n".join(ln.text for _, _, ln in task.target_annotation.all_lines(include_illegible_empty=False))
    if task.target_vqa:
        return str(task.target_vqa.get("clean_text") or task.target_vqa.get("answer") or "")
    return ""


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
        # A truncated episode that never emitted a final answer must never earn empty-target credit
        if truncated and not (prediction or "").strip():
            t_bonus, t_det = _compute_grounded_tool_bonus(task, 0.0, tool_calls_used, tool_history)
            return RewardBreakdown(
                total=0.0,
                base_total=0.0,
                format_reward=0.0,
                tool_bonus=t_bonus,
                length_penalty=len_pen,
                details={"truncated": True, "repetition_loop": False, **t_det},
            )

        is_json_fmt = task.output_format in (
            "json_lines", "json_blocks", "json_pixels", "json_dynamic", "json_schema_strict", "json_canonical", "vqa_json"
        )
        is_loop, loop_pen = detect_repetition_loop(prediction, is_structured_json=is_json_fmt)
        if is_loop:
            # Only penalize repetition beyond what the ground truth itself contains
            gt_ref = _reference_text_for_loop_check(task)
            gt_is_loop, _ = detect_repetition_loop(gt_ref, is_structured_json=is_json_fmt) if gt_ref else (False, 0.0)
            if gt_is_loop and len(prediction or "") <= int(1.35 * len(gt_ref)) + 120:
                is_loop, loop_pen = False, 0.0
        if is_loop:
            len_pen -= loop_pen

        if task.output_format in ("vqa_short", "vqa_json"):
            return self._score_vqa(task, prediction, tool_calls_used, tool_history, len_pen, is_loop)

        # Strict JSON Schema check when requested
        schema_errors: list[str] = []
        schema_fmt_r = 1.0
        if task.json_schema is not None:
            json_parse_failed = False
            try:
                parsed_raw = parse_json_lenient(prediction)
                schema_errors = validate_json_schema(parsed_raw, task.json_schema)
            except Exception as e:
                json_parse_failed = True
                schema_errors = [f"JSON parse error: {e}"]
            if schema_errors:
                if json_parse_failed:
                    t_bonus, t_det = _compute_grounded_tool_bonus(task, 0.0, tool_calls_used, tool_history)
                    return RewardBreakdown(
                        total=0.0,
                        base_total=0.0,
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
                # Soften schema errors when JSON parsed cleanly so valid content still gets partial gradient
                only_numeric_bounds = all(("< minimum " in e or "> maximum " in e) for e in schema_errors)
                schema_fmt_r = 0.70 if only_numeric_bounds else 0.35

        pred_ann, fmt_ok, err = parse_prediction_to_annotation(
            prediction, task.output_format, img_size=task.image_size, dynamic_spec=task.dynamic_spec
        )
        if not fmt_ok or pred_ann is None:
            t_bonus, t_det = _compute_grounded_tool_bonus(task, 0.0, tool_calls_used, tool_history)
            return RewardBreakdown(
                total=0.0,
                base_total=0.0,
                format_reward=0.0,
                tool_bonus=t_bonus,
                length_penalty=len_pen,
                details={"parse_error": err, "repetition_loop": is_loop, **t_det},
            )

        gt_ann = task.target_annotation or OCRAnnotation(objects=[], no_text=True)
        gt_lines = gt_ann.all_lines(include_illegible_empty=False)
        pr_lines = pred_ann.all_lines(include_illegible_empty=False)

        # Negative / empty target handling (zero floor when hallucinating text on no-text image)
        if not gt_lines:
            is_empty_pred = len(pr_lines) == 0
            r_text = 1.0 if is_empty_pred else 0.0
            base_total = r_text
            t_bonus, t_det = _compute_grounded_tool_bonus(task, base_total, tool_calls_used, tool_history)
            total = max(0.0, min(1.0, base_total + t_bonus + len_pen))
            return RewardBreakdown(
                total=total,
                base_total=base_total,
                format_reward=1.0 if is_empty_pred else 0.0,
                text_reward=r_text,
                geometry_reward=r_text,
                tool_bonus=t_bonus,
                length_penalty=len_pen,
                details={"gt_empty": True, "pred_lines": len(pr_lines), "repetition_loop": is_loop, **t_det},
            )

        # Page-level text similarity (normalize standard Markdown syntax when output_format == "markdown")
        gt_page = "".join(ln.text for _, _, ln in gt_lines)
        pr_page = "".join(ln.text for _, _, ln in pr_lines)
        page_sim = _text_sim(gt_page, pr_page)
        if task.output_format == "markdown":
            gt_md_norm = _strip_markdown_syntax("\n".join(ln.text for _, _, ln in gt_lines))
            pr_md_norm = _strip_markdown_syntax(prediction)
            page_sim = max(page_sim, _text_sim(gt_md_norm, pr_md_norm))

        # Line-level matching
        use_bbox_only = task.output_format == "json_pixels" or (
            task.output_format in ("json_dynamic", "json_schema_strict")
            and task.dynamic_spec is not None
            and task.dynamic_spec.box_kind == "bbox"
        )
        matches = _greedy_match_lines(gt_lines, pr_lines, use_bbox_only=use_bbox_only)
        denom = max(len(gt_lines), len(pr_lines))
        recall_f1 = (2.0 * len(matches) / (len(gt_lines) + len(pr_lines))) if (gt_lines or pr_lines) else 1.0
        matched_text_sim = (sum(m[3] for m in matches) / denom) if denom > 0 else 0.0
        code_str = task.code or ""
        is_free_order = code_str.startswith(("B", "BI")) or code_str in ("A4", "A14", "A19")
        if task.output_format in ("plain_text", "markdown"):
            if is_free_order:
                # Scene-text and archival manuscript/map annotation order is often arbitrary;
                # blend order-invariant line matching while keeping max with page_sim for reflowed text.
                text_reward = max(page_sim, 0.25 * page_sim + 0.75 * matched_text_sim)
            else:
                # Free-flowing document prose should not penalize reflowing soft paragraph line breaks
                text_reward = page_sim
        else:
            text_reward = 0.55 * page_sim + 0.45 * matched_text_sim

        # Unit-test OCR blending (olmOCR-2 style presence/absence/order)
        unit_det: dict[str, Any] = {}
        if task.task_type == "unit_test_ocr" and task.metadata.get("unit_tests"):
            ut_score, unit_det = _score_unit_tests(prediction, task.metadata["unit_tests"])
            text_reward = 0.55 * ut_score + 0.45 * text_reward

        # Geometry reward
        has_geom = task.output_format in ("json_canonical", "json_blocks", "json_pixels") or (
            task.output_format in ("json_dynamic", "json_schema_strict")
            and task.dynamic_spec is not None
            and task.dynamic_spec.box_key is not None
        )
        geom_reward = 0.0
        mask_iou = 0.0
        mean_poly_iou = 0.0
        tight_poly_iou = 0.0
        iou50_rate = 0.0
        iou75_rate = 0.0
        mean_bloat = 0.0
        if has_geom:
            def _pair_tight_terms(
                matched_pairs: list[tuple[tuple[float, float, float, float] | None, tuple[float, float, float, float] | None, float]],
                pair_denom: int,
            ) -> tuple[float, float, float, float]:
                if pair_denom <= 0 or not matched_pairs:
                    return 0.0, 0.0, 0.0, 0.0
                t_sum = 0.0
                c50 = 0
                c75 = 0
                bloats: list[float] = []
                for gbb, pbb, iou_v in matched_pairs:
                    iv = max(0.0, min(1.0, float(iou_v)))
                    if iv >= 0.50:
                        c50 += 1
                    if iv >= 0.75:
                        c75 += 1
                    convex_iou = 0.30 * iv + 0.70 * (iv * iv)
                    bloat = 0.0
                    if iv > 0.05 and gbb is not None and pbb is not None:
                        gw = max(1e-6, gbb[2] - gbb[0])
                        gh = max(1e-6, gbb[3] - gbb[1])
                        pw = max(1e-6, pbb[2] - pbb[0])
                        ph = max(1e-6, pbb[3] - pbb[1])
                        # Penalize vertical/horizontal box padding bloat (especially vertical H_R > 1.10)
                        bloat = min(1.0, max(0.0, (ph / gh) - 1.10) + 0.5 * max(0.0, (pw / gw) - 1.10))
                        bloats.append(bloat)
                    bloat_factor = max(0.5, 1.0 - 0.25 * bloat)
                    t_sum += convex_iou * bloat_factor
                return (
                    t_sum / pair_denom,
                    c50 / pair_denom,
                    c75 / pair_denom,
                    (sum(bloats) / len(bloats)) if bloats else 0.0,
                )

            if task.output_format == "json_blocks":
                gt_bpolys = []
                gt_bb_list = []
                for o in gt_ann.objects:
                    pts = [
                        pt
                        for ln in o.lines
                        if not (ln.illegible and not (ln.text or "").strip())
                        for pt in (ln.polygon or [])
                    ]
                    bb = polygon_to_bbox(pts)
                    if bb:
                        gt_bb_list.append(bb)
                        gt_bpolys.append([Point(x=bb[0], y=bb[1]), Point(x=bb[2], y=bb[1]), Point(x=bb[2], y=bb[3]), Point(x=bb[0], y=bb[3])])
                pr_bpolys = []
                pr_bb_list = []
                for o in pred_ann.objects:
                    pts = [pt for ln in o.lines for pt in (ln.polygon or [])]
                    bb = polygon_to_bbox(pts)
                    if bb:
                        pr_bb_list.append(bb)
                        pr_bpolys.append([Point(x=bb[0], y=bb[1]), Point(x=bb[2], y=bb[1]), Point(x=bb[2], y=bb[3]), Point(x=bb[0], y=bb[3])])
                mask_iou = _raster_mask_iou(gt_bpolys, pr_bpolys)
                if gt_bpolys and pr_bpolys:
                    used = set()
                    ious = []
                    block_pairs = []
                    for gi_b, gp in enumerate(gt_bpolys):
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
                            block_pairs.append((gt_bb_list[gi_b], pr_bb_list[best_j], best_v))
                    b_denom = max(len(gt_bpolys), len(pr_bpolys))
                    mean_poly_iou = sum(ious) / b_denom
                    tight_poly_iou, iou50_rate, iou75_rate, mean_bloat = _pair_tight_terms(block_pairs, b_denom)
                geom_reward = 0.75 * mean_poly_iou + 0.25 * mask_iou
            else:
                gt_polys = [ln.polygon for _, _, ln in gt_lines if ln.polygon]
                pr_polys = [ln.polygon for _, _, ln in pr_lines if ln.polygon]
                mask_iou = _raster_mask_iou(gt_polys, pr_polys, use_bbox_only=use_bbox_only)
                mean_poly_iou = (sum(m[2] for m in matches) / denom) if denom > 0 else 0.0
                line_pairs = [
                    (
                        polygon_to_bbox(gt_lines[gi][2].polygon or []),
                        polygon_to_bbox(pr_lines[pi][2].polygon or []),
                        iv,
                    )
                    for gi, pi, iv, _ in matches
                ]
                tight_poly_iou, iou50_rate, iou75_rate, mean_bloat = _pair_tight_terms(line_pairs, denom)
                geom_reward = 0.75 * mean_poly_iou + 0.25 * mask_iou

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

        # Task-appropriate weighting with content-gated format term (eliminates junk floors like "x" -> 0.16)
        if not pr_lines:
            base_total = 0.0
        else:
            if task.task_type == "spot_text" and has_geom:
                w_fmt, content_sum = 0.15, 0.20 * text_reward + 0.65 * geom_reward
            elif task.output_format == "json_canonical":
                w_fmt, content_sum = 0.10, 0.30 * text_reward + 0.35 * geom_reward + 0.10 * grp_reward + 0.15 * attr_reward
            elif task.output_format == "json_schema_strict":
                if has_geom and has_attrs:
                    w_fmt, content_sum = 0.20, 0.35 * text_reward + 0.35 * geom_reward + 0.10 * attr_reward
                elif has_geom:
                    w_fmt, content_sum = 0.20, 0.35 * text_reward + 0.45 * geom_reward
                else:
                    w_fmt, content_sum = 0.20, 0.80 * text_reward
            elif has_geom and has_attrs:
                w_fmt, content_sum = 0.12, 0.40 * text_reward + 0.38 * geom_reward + 0.10 * attr_reward
            elif has_geom:
                w_fmt, content_sum = 0.15, 0.40 * text_reward + 0.45 * geom_reward
            elif has_attrs:
                w_fmt, content_sum = 0.15, 0.70 * text_reward + 0.15 * attr_reward
            else:
                w_fmt, content_sum = 0.15, 0.85 * text_reward

            content_norm = content_sum / max(1e-6, 1.0 - w_fmt)
            fmt_gate = min(1.0, content_norm / 0.25)
            base_total = w_fmt * schema_fmt_r * fmt_gate + content_sum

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
        if has_geom:
            det["tight_poly_iou"] = round(tight_poly_iou, 4)
            det["iou50_rate"] = round(iou50_rate, 3)
            det["iou75_rate"] = round(iou75_rate, 3)
            det["mean_bloat"] = round(mean_bloat, 3)
        if schema_errors:
            det["schema_errors"] = schema_errors[:5]
        return RewardBreakdown(
            total=total,
            base_total=base_total,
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

    @staticmethod
    def _extract_vqa_number(pred_clean: str, allow_float: bool = True) -> float | None:
        cleaned = re.sub(r"[*_`~]", "", pred_clean)
        cleaned = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", cleaned).strip(" \"'.,!?;:")
        num_pat = r"-?\d+(?:\.\d+)?"
        all_nums = re.findall(num_pat, cleaned)
        if not all_nums:
            return None
        chosen = all_nums[0]
        if len(all_nums) > 1:
            cue_matches = re.findall(
                rf"\b(?:final\s+answer|answer|total|result|sum|difference|range|maximum|minimum|max|min|count)\s*(?:is|:|=)\s*[$€£¥]?\s*({num_pat})",
                cleaned,
                flags=re.IGNORECASE,
            )
            if cue_matches:
                chosen = cue_matches[-1]
            else:
                eq_m = re.search(rf"[=:]\s*[$€£¥]?\s*({num_pat})\s*[%a-zA-Z]*\s*$", cleaned)
                if eq_m:
                    chosen = eq_m.group(1)
        try:
            fval = float(chosen)
        except ValueError:
            return None
        if not allow_float and abs(fval - round(fval)) > 1e-6:
            return None
        return fval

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
        pred_clean = pred.strip(" \"'`.,!?;:*_~")

        r = 0.0
        fmt_r = 1.0 if pred_clean else 0.0
        geom_r = 0.0
        extra_det: dict[str, Any] = {}

        if kind == "yes_no":
            has_yes = bool(re.search(r"\byes\b", pred_clean, re.IGNORECASE))
            has_no = bool(re.search(r"\bno\b", pred_clean, re.IGNORECASE))
            m = _YES_NO_RE.match(pred_clean)
            if m and not (has_yes and has_no):
                r = 1.0 if m.group(1).lower() == ans.lower() else 0.0

        elif kind == "int":
            fval = self._extract_vqa_number(pred_clean, allow_float=False)
            if fval is not None:
                val = int(round(fval))
                target_int = int(ans)
                tol = int(vqa.get("tol", 0))
                if val == target_int:
                    r = 1.0
                elif abs(val - target_int) <= tol:
                    r = 0.6

        elif kind == "float":
            val = self._extract_vqa_number(pred_clean, allow_float=True)
            if val is not None:
                target_f = float(vqa.get("answer_float", ans))
                tol = float(vqa.get("tol", 0.01))
                if abs(val - target_f) <= max(tol, 1e-4):
                    r = 1.0
                elif abs(target_f) > 1e-6 and abs(val - target_f) / abs(target_f) <= 0.02:
                    r = 0.7

        elif kind == "exact_ci":
            r = 1.0 if pred_clean.lower() == ans.lower() else (0.5 if pred_clean.lower().split("-")[0] == ans.lower().split("-")[0] else 0.0)

        elif kind == "color":
            r = _score_color_answer(pred_clean, ans, str(vqa.get("family", "")))

        elif kind == "unanswerable":
            r = 1.0 if _ABSTENTION_EXACT_RE.match(pred_clean) else 0.0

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
                        ans_r = _score_color_answer(pred_ans, ans, str(vqa.get("family", "")))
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
                    r = 0.45 * ans_r + 0.35 * geom_r + 0.20 * math.sqrt(max(0.0, ans_r * geom_r))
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
                    if exp_status == "exact":
                        final_sim = _text_sim(pr_txt, clean_txt)
                        r = 0.35 * status_ok + 0.65 * final_sim
                    else:
                        edit_fix, final_sim = _score_verify_correct_local(draft_txt, clean_txt, pr_txt)
                        r = 0.15 * status_ok + 0.55 * edit_fix + (0.30 * final_sim if edit_fix > 0.05 else 0.0)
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
            base_total=r,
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
