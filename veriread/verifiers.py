"""Deterministic extractors & verifiers for numeric reasoning, rule logic, tables, unit tests, and minimal-diff OCR."""
from __future__ import annotations

import random
import re
from typing import Any

from .schema import OCRAnnotation, polygon_to_bbox

# ---- Reliable Numeric Extraction ----

_CURRENCY_RE = re.compile(
    r"(?P<sym>[$€£¥])\s*(?P<val>\d{1,3}(?:[.,]\d{3})+(?:[.,]\d{1,2})?|\d{1,6}(?:[.,]\d{1,2})?)(?!\d)"
)
_PERCENT_RE = re.compile(r"(?<!\w)(?P<val>\d{1,3}(?:\.\d{1,2})?)\s*%")
_YEAR_RE = re.compile(r"(?<![\d#$€£¥])(?P<val>1[89]\d{2}|20\d{2})(?!\d|\s*(?:px|mm|cm|km|kg|mg|ml|gb|mb|m|ft|w|v|hz|%)\b)", re.IGNORECASE)
_YEAR_CONTEXT_RE = re.compile(
    r"(?:\b(?:year|born|died|est\.?|since|founded|circa|issued|expires?|dated?|published|edition|anniversary|"
    r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|"
    r"oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b|©|\b\d{1,2}[/\-.]\d{1,2}[/\-.](?:1[89]|20)\d{2}\b|\b(?:1[89]|20)\d{2}[/\-.]\d{1,2}[/\-.]\d{1,2}\b)",
    re.IGNORECASE,
)
_UNIT_RE = re.compile(
    r"(?<!\w)(?P<val>\d{1,5}(?:\.\d{1,2})?)\s*(?P<unit>km/h|mph|km|kg|ml|mg|cm|mm|gb|mb)\b",
    re.IGNORECASE,
)
_TOTAL_WORD_RE = re.compile(r"\b(total|subtotal|sub-total|balance|amount due|grand total|tax|sum)\b", re.IGNORECASE)


def _parse_currency_number(raw: str) -> float | None:
    s = raw.strip()
    if "," in s and "." in s:
        # Whichever separator appears last is the decimal mark
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif "," in s:
        # European decimal comma (e.g. "2,90" or "12,5") vs thousands separator ("1,000")
        parts = s.split(",")
        if len(parts) == 2 and len(parts[1]) in (1, 2):
            s = parts[0] + "." + parts[1]
        elif all(len(p) == 3 for p in parts[1:]):
            s = "".join(parts)
        else:
            return None
    try:
        return float(s)
    except ValueError:
        return None


def _fmt_num(x: float) -> str:
    if abs(x - round(x)) < 1e-6:
        return str(int(round(x)))
    return f"{x:.2f}".rstrip("0").rstrip(".")


def extract_numeric_reasoning_candidates(ann: OCRAnnotation) -> list[dict[str, Any]]:
    """
    Extract strictly unambiguous numeric groups from GT text for verifiable arithmetic VQA.
    Returns a list of candidate specs: {kind, label, values, allow_sum, items_hint, evidence_boxes}.
    """
    lines = [(ln.text.strip(), polygon_to_bbox(ln.polygon)) for _, _, ln in ann.all_lines() if ln.text.strip()]
    if not lines:
        return []

    cands: list[dict[str, Any]] = []

    # 1. Currency values grouped by symbol
    by_sym: dict[str, list[tuple[float, str, tuple[float, float, float, float] | None]]] = {}
    has_total_line = False
    for txt, bb in lines:
        if _TOTAL_WORD_RE.search(txt):
            has_total_line = True
        for m in _CURRENCY_RE.finditer(txt):
            sym = m.group("sym")
            val = _parse_currency_number(m.group("val"))
            if val is not None:
                by_sym.setdefault(sym, []).append((val, txt, bb))
    for sym, items in by_sym.items():
        if len(items) >= 2:
            vals = [v for v, _, _ in items]
            if len(set(vals)) >= 2:
                cands.append({
                    "kind": "currency",
                    "label": f"{sym} price",
                    "values": vals,
                    "allow_sum": (not has_total_line) and len(vals) <= 6,
                    "items_hint": f"{len(vals)} values in {sym}",
                    "evidence_boxes": [b for _, _, b in items if b],
                })

    # 2. Percentages
    pcts: list[tuple[float, tuple[float, float, float, float] | None]] = []
    for txt, bb in lines:
        for m in _PERCENT_RE.finditer(txt):
            pcts.append((float(m.group("val")), bb))
    if len(pcts) >= 2 and len({v for v, _ in pcts}) >= 2:
        cands.append({
            "kind": "percent",
            "label": "percentage",
            "values": [v for v, _ in pcts],
            "allow_sum": len(pcts) <= 5,
            "items_hint": f"{len(pcts)} percentages",
            "evidence_boxes": [b for _, b in pcts if b],
        })

    # 3. Years (require date/year context on the line to avoid matching order/model/pixel numbers)
    years: list[tuple[int, tuple[float, float, float, float] | None]] = []
    seen_y: set[int] = set()
    for txt, bb in lines:
        if not _YEAR_CONTEXT_RE.search(txt):
            continue
        for m in _YEAR_RE.finditer(txt):
            yv = int(m.group("val"))
            if yv not in seen_y:
                seen_y.add(yv)
                years.append((yv, bb))
    if len(years) >= 2:
        cands.append({
            "kind": "year",
            "label": "year",
            "values": [float(v) for v, _ in years],
            "allow_sum": False,
            "items_hint": f"{len(years)} years",
            "evidence_boxes": [b for _, b in years if b],
        })

    # 4. Same-unit measurements
    by_unit: dict[str, list[tuple[float, tuple[float, float, float, float] | None]]] = {}
    for txt, bb in lines:
        for m in _UNIT_RE.finditer(txt):
            u = m.group("unit").lower()
            by_unit.setdefault(u, []).append((float(m.group("val")), bb))
    for u, items in by_unit.items():
        if len(items) >= 2 and len({v for v, _ in items}) >= 2:
            cands.append({
                "kind": "unit",
                "label": f"{u} measurement",
                "values": [v for v, _ in items],
                "allow_sum": len(items) <= 5,
                "items_hint": f"{len(items)} {u} values",
                "evidence_boxes": [b for _, b in items if b],
            })

    return cands


# ---- Reliable Rule / Sign Conditional Logic ----

_TIME_RANGE_24_RE = re.compile(
    r"(?<!\d)(?P<h1>[01]?\d|2[0-3]):(?P<m1>[0-5]\d)\s*(?:-|–|—|to)\s*(?P<h2>[01]?\d|2[0-3]):(?P<m2>[0-5]\d)(?!\d)",
    re.IGNORECASE,
)
_TIME_RANGE_12_RE = re.compile(
    r"(?<!\d)(?P<h1>1[0-2]|0?[1-9])(?::(?P<m1>[0-5]\d))?\s*(?P<ap1>am|pm)\s*(?:-|–|—|to)\s*"
    r"(?P<h2>1[0-2]|0?[1-9])(?::(?P<m2>[0-5]\d))?\s*(?P<ap2>am|pm)\b",
    re.IGNORECASE,
)
_LIMIT_PATTERNS: list[tuple[re.Pattern[str], str, str]] = [
    (re.compile(r"\bSPEED\s+LIMIT\s+(\d{1,3})\b", re.IGNORECASE), "max", "mph"),
    (re.compile(r"\bMAX(?:IMUM)?\s+(?:SPEED\s+)?(\d{1,3})\s*(km/h|mph)\b", re.IGNORECASE), "max", ""),
    (re.compile(r"\b(?:WEIGHT\s+LIMIT|MAX\s+WEIGHT)\s+(\d{1,3}(?:\.\d)?)\s*(tons?|t|kg|lbs?)\b", re.IGNORECASE), "max", ""),
    (re.compile(r"\b(?:MAX\s+HEIGHT|CLEARANCE)\s+(\d{1,2}(?:\.\d{1,2})?)\s*(m|ft)\b", re.IGNORECASE), "max", ""),
    (re.compile(r"\b(?:AGE|MUST\s+BE)\s+(\d{2})\+", re.IGNORECASE), "min", "years old"),
]
_PROHIBITION_PATTERNS: list[tuple[re.Pattern[str], str, str]] = [
    (re.compile(r"\bNO\s+PARKING\b", re.IGNORECASE), "parking", "park here"),
    (re.compile(r"\bNO\s+SMOKING\b", re.IGNORECASE), "smoking", "smoke here"),
    (re.compile(r"\b(?:DO\s+NOT\s+ENTER|NO\s+ENTRY)\b", re.IGNORECASE), "entering", "enter here"),
    (re.compile(r"\bNO\s+PETS\b", re.IGNORECASE), "bringing pets", "bring pets"),
    (re.compile(r"\bNO\s+PHOTOGRAPHY\b", re.IGNORECASE), "taking photographs", "take photos here"),
    (re.compile(r"\bNO\s+LEFT\s+TURN\b", re.IGNORECASE), "making a left turn", "turn left here"),
    (re.compile(r"\bNO\s+U-?TURN\b", re.IGNORECASE), "making a U-turn", "make a U-turn here"),
    (re.compile(r"\bNO\s+FOOD\s+OR\s+DRINK\b", re.IGNORECASE), "eating or drinking", "eat or drink here"),
]
_EXCEPTION_RE = re.compile(r"\b(except|unless|permit|authorized|sunday|saturday|holiday|only\s+between)\b", re.IGNORECASE)


def _to_24h_minutes(h: int, m: int, ap: str) -> int:
    ap_l = ap.lower()
    if ap_l == "am":
        h = 0 if h == 12 else h
    else:
        h = 12 if h == 12 else h + 12
    return h * 60 + m


def _fmt_time_24(mins: int) -> str:
    mins = mins % (24 * 60)
    return f"{mins // 60:02d}:{mins % 60:02d}"


def extract_reliable_rules(ann: OCRAnnotation) -> list[dict[str, Any]]:
    """
    Detect strictly unambiguous conditional rules (time ranges, numeric limits, prohibitions).
    Returns empty list when no clean rule exists so we never generate noisy/unverifiable questions.
    """
    lines = [(ln.text.strip(), polygon_to_bbox(ln.polygon)) for _, _, ln in ann.all_lines() if ln.text.strip()]
    if not lines:
        return []
    full_text = "\n".join(t for t, _ in lines)
    rules: list[dict[str, Any]] = []

    # 1. Time ranges (only when a single unambiguous range appears in the image to avoid multi-day ambiguity)
    time_hits: list[tuple[int, int, str, tuple[float, float, float, float] | None]] = []
    for txt, bb in lines:
        for m in _TIME_RANGE_24_RE.finditer(txt):
            s = int(m.group("h1")) * 60 + int(m.group("m1"))
            e = int(m.group("h2")) * 60 + int(m.group("m2"))
            if 0 <= s < e <= 23 * 60 + 59 and (e - s) >= 120:
                time_hits.append((s, e, m.group(0), bb))
        for m in _TIME_RANGE_12_RE.finditer(txt):
            s = _to_24h_minutes(int(m.group("h1")), int(m.group("m1") or 0), m.group("ap1"))
            e = _to_24h_minutes(int(m.group("h2")), int(m.group("m2") or 0), m.group("ap2"))
            if 0 <= s < e <= 23 * 60 + 59 and (e - s) >= 120:
                time_hits.append((s, e, m.group(0), bb))
    if len(time_hits) == 1:
        s, e, raw, bb = time_hits[0]
        rules.append({
            "kind": "time_range",
            "start_min": s,
            "end_min": e,
            "raw": raw,
            "evidence_box": bb,
        })

    # 2. Numeric limits
    for txt, bb in lines:
        for pat, polarity, default_unit in _LIMIT_PATTERNS:
            m = pat.search(txt)
            if m:
                val = float(m.group(1))
                unit = m.group(2) if m.lastindex and m.lastindex >= 2 and m.group(2) else default_unit
                if val > 0:
                    rules.append({
                        "kind": "limit",
                        "polarity": polarity,
                        "limit_val": val,
                        "unit": unit,
                        "raw": m.group(0),
                        "evidence_box": bb,
                    })

    # 3. Prohibitions (only if no exception clause in image)
    if not _EXCEPTION_RE.search(full_text):
        for txt, bb in lines:
            for pat, action, verb_phrase in _PROHIBITION_PATTERNS:
                m = pat.search(txt)
                if m:
                    rules.append({
                        "kind": "prohibition",
                        "action": action,
                        "verb_phrase": verb_phrase,
                        "raw": m.group(0),
                        "evidence_box": bb,
                    })

    return rules


# ---- Unanswerable / Abstention VQA ----

_UNANSWERABLE_CHECKS: list[tuple[str, re.Pattern[str], list[str]]] = [
    (
        "email",
        re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
        [
            "What email address is listed in this image?",
            "Transcribe the contact email shown in this image.",
        ],
    ),
    (
        "phone",
        re.compile(r"(?:\+?\d[\d\s\-().]{7,}\d)"),
        [
            "What telephone number is printed in this image?",
            "What is the phone number shown in this image?",
        ],
    ),
    (
        "url",
        re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE),
        [
            "What website URL is shown in this image?",
            "Transcribe the web address listed in this image.",
        ],
    ),
    (
        "price",
        _CURRENCY_RE,
        [
            "What is the total price in dollars or euros listed in this image?",
            "What monetary amount is charged according to this image?",
        ],
    ),
    (
        "year",
        _YEAR_RE,
        [
            "In what 4-digit year was this document/sign dated?",
            "What calendar year is mentioned in this image?",
        ],
    ),
    (
        "percent",
        _PERCENT_RE,
        [
            "What percentage discount or rate is stated in this image?",
            "What percentage figure appears in this image?",
        ],
    ),
    (
        "isbn",
        re.compile(r"\bISBN\b", re.IGNORECASE),
        [
            "What is the ISBN number printed in this image?",
        ],
    ),
]


def build_unanswerable_question(ann: OCRAnnotation, rng: random.Random) -> str:
    """Return a realistic question whose answer is provably absent from `ann`."""
    full_text = "\n".join(ln.text for _, _, ln in ann.all_lines())
    eligible: list[str] = []
    for _, pat, qs in _UNANSWERABLE_CHECKS:
        if pat.search(full_text) is None:
            eligible.extend(qs)
    if eligible:
        return rng.choice(eligible)
    # Fallback: ask for a guaranteed-absent decoy label
    for decoy in ("INVOICE #99421", "PLATFORM 7B", "BATCH CODE XZ-991", "GATE C42"):
        if decoy.lower() not in full_text.lower():
            return f'What value or text appears directly next to "{decoy}" in this image?'
    return "What is the author's home street address in this image?"


_CLEAN_FALLBACK_TOKENS: list[str] = [
    "Account", "Address", "Amount", "Annual", "Approval", "Archive", "Balance", "Billing",
    "Branch", "Building", "Calendar", "Catalog", "Center", "Chapter", "Client", "Company",
    "Contact", "Contract", "Country", "Credit", "Customer", "Delivery", "Department", "Detail",
    "Directory", "Discount", "District", "Document", "Edition", "Employee", "Entrance", "Exhibit",
    "Expense", "Facility", "Feature", "Finance", "Gallery", "General", "Heading", "History",
    "Hospital", "Index", "Industry", "Inquiry", "Inspection", "Institute", "Insurance", "Inventory",
    "Invoice", "Journal", "Library", "License", "Location", "Manager", "Manual", "Market",
    "Material", "Meeting", "Member", "Message", "Method", "Minutes", "Module", "Monitor",
    "National", "Network", "Notice", "Number", "Office", "Order", "Package", "Partner",
    "Passage", "Patient", "Payment", "Period", "Permit", "Policy", "Portal", "Position",
    "Practice", "Process", "Product", "Profile", "Program", "Project", "Property", "Protocol",
    "Public", "Quarter", "Receipt", "Record", "Region", "Register", "Release", "Report",
    "Request", "Reserve", "Result", "Return", "Review", "Sample", "Schedule", "Section",
    "Security", "Service", "Session", "Shipping", "Standard", "Station", "Status", "Storage",
    "Student", "Subject", "Summary", "Support", "Surface", "System", "Target", "Terminal",
    "Theater", "Ticket", "Timeline", "Transfer", "Transit", "Travel", "Update", "Utility",
    "Vendor", "Version", "Visitor", "Voucher", "Warning", "Website", "Window", "Workshop",
]


def _match_word_case(word: str, template: str) -> str:
    if template.isupper():
        return word.upper()
    if template.islower():
        return word.lower()
    if template[:1].isupper() and template[1:].islower():
        return word.capitalize()
    return word


def _clean_fallback_token(cue: str, full_low: str, rng: random.Random) -> str | None:
    """Produce a realistic, correctly-spelled absent token (digits perturbed or real dictionary word)."""
    chars = list(cue)
    d_idxs = [i for i, c in enumerate(chars) if c.isdigit()]
    if d_idxs:
        for _ in range(8):
            c2 = list(chars)
            for i in rng.sample(d_idxs, k=min(len(d_idxs), rng.randint(1, 2))):
                c2[i] = str((int(c2[i]) + rng.randint(1, 8)) % 10)
            cand = "".join(c2)
            if cand and cand.lower() not in full_low:
                return cand
    # Sample a genuine real word matched in length and casing (never misspelled gibberish)
    tlen = len(cue)
    near = [w for w in _CLEAN_FALLBACK_TOKENS if abs(len(w) - tlen) <= 3 and w.lower() not in full_low]
    pool = near or [w for w in _CLEAN_FALLBACK_TOKENS if w.lower() not in full_low]
    if pool:
        return _match_word_case(rng.choice(pool), cue)
    return None


def build_balanced_abstention_qa(
    ann: OCRAnnotation,
    rng: random.Random,
    *,
    negative_pool: Any = None,
    sample: Any = None,
    prompt_split: str = "train",
) -> tuple[str, bool, str | None]:
    """
    Build a (question, is_answerable, answer_or_none) pair using the EXACT SAME question templates
    for both answerable and unanswerable cases, and real cross-image tokens for unanswerable lookups.
    """
    from .prompts import VQA_GROUNDED_LINE_LOOKUP_QUESTIONS, pick_prompt

    lines = [ln.text.strip() for _, _, ln in ann.all_lines() if ln.text.strip()]
    full_text = "\n".join(lines)
    full_low = full_text.lower()

    # 1. Check entity-type templates from _UNANSWERABLE_CHECKS that have a unique unambiguous match
    answerable_entity: list[tuple[str, str]] = []
    unanswerable_entity: list[str] = []
    for kind, pat, qs in _UNANSWERABLE_CHECKS:
        matches = list(pat.finditer(full_text))
        if not matches:
            unanswerable_entity.extend(qs)
        elif kind != "isbn":
            uniq_vals = list(dict.fromkeys(m.group(0).strip() for m in matches))
            if len(uniq_vals) == 1:
                answerable_entity.append((rng.choice(qs), uniq_vals[0]))

    # 2. Matched-template token-line lookup pairs (identical templates for present vs absent token)
    from collections import Counter

    tok_counts: Counter[str] = Counter()
    line_toks: list[tuple[str, list[str]]] = []
    for ln_txt in lines:
        toks = list(dict.fromkeys(w for w in re.findall(r"[^\s,.;:!?()\[\]\"']+", ln_txt) if len(w) >= 4))
        line_toks.append((ln_txt, toks))
        for w in toks:
            tok_counts[w.lower()] += 1
    uniq_cands = [
        (ln_txt, w)
        for ln_txt, toks in line_toks
        for w in toks
        if tok_counts[w.lower()] == 1 and w != ln_txt
    ]

    want_answerable = bool(lines) and (rng.random() < 0.50)

    if want_answerable:
        if answerable_entity and (not uniq_cands or rng.random() < 0.60):
            q, ans = rng.choice(answerable_entity)
            return q, True, ans
        if uniq_cands:
            ans_txt, cue = rng.choice(uniq_cands)
            q = pick_prompt(VQA_GROUNDED_LINE_LOOKUP_QUESTIONS, rng, split=prompt_split, cue=cue)  # type: ignore[arg-type]
            return q, True, ans_txt
        if answerable_entity:
            q, ans = rng.choice(answerable_entity)
            return q, True, ans

    # Unanswerable branch: match the same template family as answerable so wording doesn't leak!
    if uniq_cands and (not unanswerable_entity or rng.random() < 0.50):
        _, ref_cue = rng.choice(uniq_cands)
        neg_cue: str | None = None
        if negative_pool is not None and sample is not None:
            neg_cue = negative_pool.sample_negative_token(
                sample, rng, prefer_len=len(ref_cue), forbid_text_lower=full_low
            )
        if not neg_cue:
            neg_cue = _clean_fallback_token(ref_cue, full_low, rng)
        if neg_cue and neg_cue.lower() not in full_low:
            q = pick_prompt(VQA_GROUNDED_LINE_LOOKUP_QUESTIONS, rng, split=prompt_split, cue=neg_cue)  # type: ignore[arg-type]
            return q, False, None

    if unanswerable_entity:
        return rng.choice(unanswerable_entity), False, None
    return build_unanswerable_question(ann, rng), False, None


# ---- Table Cell-Relation Extractor ----

def extract_table_grid(ann: OCRAnnotation) -> dict[str, Any] | None:
    """
    Extract a structured 2D table grid and (row, col, value) relations if the sample has a table:
      1) From `ann.structures["tables"]` if present, OR
      2) Geometrically from `table_cell` blocks (or aligned multi-column lines with >=2 rows x >=2 cols).
    """
    # 1. Explicit structures.tables
    if isinstance(ann.structures, dict):
        tables = ann.structures.get("tables")
        if isinstance(tables, list) and tables:
            t0 = tables[0]
            rows_raw = t0.get("rows") if isinstance(t0, dict) else (t0 if isinstance(t0, list) else None)
            if isinstance(rows_raw, list) and len(rows_raw) >= 2:
                grid = [[str(c).strip() for c in r] for r in rows_raw if isinstance(r, list) and len(r) >= 2]
                if len(grid) >= 2 and min(len(r) for r in grid) >= 2:
                    return _grid_to_relations(grid)

    # 2. Geometric inference from table_cell blocks (preferred) or all blocks if clearly tabular
    cell_objs = [o for o in ann.objects if o.type == "table_cell"]
    if len(cell_objs) < 4:
        return None

    cells: list[tuple[str, tuple[float, float, float, float]]] = []
    for o in cell_objs:
        txt = " ".join(ln.text.strip() for ln in o.lines if ln.text.strip()).strip()
        pts = [pt for ln in o.lines for pt in (ln.polygon or [])]
        bb = polygon_to_bbox(pts)
        if txt and bb:
            cells.append((txt, bb))
    if len(cells) < 4:
        return None

    # Cluster into rows by y-center proximity
    cells.sort(key=lambda c: 0.5 * (c[1][1] + c[1][3]))
    avg_h = sum(c[1][3] - c[1][1] for c in cells) / len(cells)
    y_tol = max(1.2, avg_h * 0.65)
    row_clusters: list[list[tuple[str, tuple[float, float, float, float]]]] = []
    for item in cells:
        cy = 0.5 * (item[1][1] + item[1][3])
        if not row_clusters:
            row_clusters.append([item])
        else:
            prev_cy = sum(0.5 * (x[1][1] + x[1][3]) for x in row_clusters[-1]) / len(row_clusters[-1])
            if abs(cy - prev_cy) <= y_tol:
                row_clusters[-1].append(item)
            else:
                row_clusters.append([item])

    # Sort each row left-to-right and require consistent column count >= 2
    row_clusters = [sorted(r, key=lambda c: c[1][0]) for r in row_clusters if len(r) >= 2]
    if len(row_clusters) < 2:
        return None
    col_counts = [len(r) for r in row_clusters]
    n_cols = max(set(col_counts), key=col_counts.count)
    clean_rows = [r for r in row_clusters if len(r) == n_cols]
    if len(clean_rows) < 2 or n_cols < 2:
        return None

    grid = [[txt for txt, _ in r] for r in clean_rows]
    boxes = [[bb for _, bb in r] for r in clean_rows]
    res = _grid_to_relations(grid)
    res["boxes"] = boxes
    return res


def _grid_to_relations(grid: list[list[str]]) -> dict[str, Any]:
    headers = grid[0]
    relations: list[dict[str, str]] = []
    for r_idx in range(1, len(grid)):
        row_label = grid[r_idx][0]
        if not row_label:
            continue
        for c_idx in range(1, min(len(headers), len(grid[r_idx]))):
            col_h = headers[c_idx]
            val = grid[r_idx][c_idx]
            if col_h and val:
                relations.append({
                    "row": row_label,
                    "col": col_h,
                    "value": val,
                    "r_idx": str(r_idx),
                    "c_idx": str(c_idx),
                })
    adjacencies: list[dict[str, Any]] = []
    for r in range(len(grid)):
        for c in range(len(grid[r])):
            if c + 1 < len(grid[r]) and grid[r][c] and grid[r][c + 1] and grid[r][c] != grid[r][c + 1]:
                adjacencies.append({"dir": "right", "anchor": grid[r][c], "target": grid[r][c + 1], "r": r, "c": c + 1})
            if r + 1 < len(grid) and c < len(grid[r + 1]) and grid[r][c] and grid[r + 1][c] and grid[r][c] != grid[r + 1][c]:
                adjacencies.append({"dir": "below", "anchor": grid[r][c], "target": grid[r + 1][c], "r": r + 1, "c": c})
    return {"grid": grid, "relations": relations, "adjacencies": adjacencies}


# ---- Presence & Absence Unit Tests (olmOCR-2 style) ----

_UNIT_TEST_DECOYS = [
    "CONFIDENTIAL DRAFT",
    "EXIT ONLY",
    "INVOICE #99421",
    "PLATFORM 7B",
    "RESERVED PARKING",
    "BATCH CODE XZ-991",
    "HIGH VOLTAGE",
    "VOID IF DETACHED",
    "APPROVED BY BOARD",
    "SERIAL NO. 88412",
]


def build_unit_tests(ann: OCRAnnotation, rng: random.Random) -> dict[str, Any]:
    """Build deterministic present / absent / reading-order unit tests from GT."""
    lines = [ln.text.strip() for _, _, ln in ann.all_lines() if len(ln.text.strip()) >= 3]
    full_low = "\n".join(lines).lower()

    # Present assertions: pick 2..5 distinct salient lines
    unique_lines = list(dict.fromkeys(lines))
    k_pres = min(len(unique_lines), rng.randint(2, 5)) if unique_lines else 0
    present = rng.sample(unique_lines, k=k_pres) if k_pres > 0 else []

    # Absent assertions: pick 2..3 decoys provably absent
    avail_decoys = [d for d in _UNIT_TEST_DECOYS if d.lower() not in full_low]
    absent = rng.sample(avail_decoys, k=min(len(avail_decoys), rng.randint(2, 3))) if avail_decoys else []

    # Order assertions: pick 1..3 pairs (a, b) where a appears strictly before b and both occur once
    order_pairs: list[list[str]] = []
    singleton_indices = [
        (i, ln) for i, ln in enumerate(lines)
        if full_low.count(ln.lower()) == 1 and len(ln) >= 4
    ]
    if len(singleton_indices) >= 2:
        n_pairs = min(3, len(singleton_indices) // 2)
        for _ in range(n_pairs * 3):
            if len(order_pairs) >= n_pairs:
                break
            a, b = sorted(rng.sample(singleton_indices, 2), key=lambda x: x[0])
            pair = [a[1], b[1]]
            if pair not in order_pairs:
                order_pairs.append(pair)

    return {"present": present, "absent": absent, "order": order_pairs}


# ---- OCR Verification & Minimal-Diff Corruption ----

_CONFUSABLES: list[tuple[str, str]] = [
    ("0", "O"), ("O", "0"), ("1", "l"), ("l", "1"), ("5", "S"), ("S", "5"),
    ("8", "B"), ("B", "8"), ("rn", "m"), ("m", "rn"), ("cl", "d"), ("vv", "w"),
    ("a", "e"), ("e", "a"), ("i", "l"), ("n", "u"), ("u", "n"),
]


def corrupt_transcript(
    lines: list[str],
    rng: random.Random,
    n_edits: int | None = None,
    extra_tokens: list[str] | None = None,
) -> tuple[str, list[str]]:
    """
    Apply 1..3 realistic OCR corruptions to `lines` and return `(corrupted_text, edit_log)`.
    Guarantees the corrupted text differs from the original if `lines` is non-empty.
    """
    if not lines:
        return "CORRUPTED HALLUCINATION", ["injected_line"]
    work = list(lines)
    k = n_edits if n_edits is not None else rng.randint(1, min(3, max(1, len(work))))
    edits: list[str] = []

    for _ in range(k):
        ops = ["char_sub", "digit_swap"]
        if len(work) >= 3:
            ops.append("drop_line")
            ops.append("dup_line")
        ops.append("insert_word")
        op = rng.choice(ops)

        if op == "char_sub":
            idxs = list(range(len(work)))
            rng.shuffle(idxs)
            applied = False
            for idx in idxs:
                for src, dst in rng.sample(_CONFUSABLES, len(_CONFUSABLES)):
                    if src in work[idx]:
                        work[idx] = work[idx].replace(src, dst, 1)
                        edits.append(f"char_sub:{src}->{dst}@L{idx}")
                        applied = True
                        break
                if applied:
                    break
            if applied:
                continue

        if op == "digit_swap":
            digit_lines = [i for i, l in enumerate(work) if re.search(r"\d{2}", l)]
            if digit_lines:
                idx = rng.choice(digit_lines)
                m = re.search(r"(\d)(\d)", work[idx])
                if m and m.group(1) != m.group(2):
                    s, e = m.span()
                    work[idx] = work[idx][:s] + m.group(2) + m.group(1) + work[idx][e:]
                    edits.append(f"digit_swap@L{idx}")
                    continue

        if op == "drop_line" and len(work) >= 3:
            idx = rng.randrange(len(work))
            work.pop(idx)
            edits.append(f"drop_line@L{idx}")
            continue

        if op == "dup_line" and len(work) >= 3:
            idx = rng.randrange(len(work))
            non_adj = [p for p in range(len(work) + 1) if p != idx and p != idx + 1]
            ins_pos = rng.choice(non_adj)
            work.insert(ins_pos, work[idx])
            edits.append(f"dup_line@L{idx}->L{ins_pos}")
            continue

        # Fallback: insert a realistic contextual token at a random word boundary inside a line
        idx = rng.randrange(len(work))
        words = work[idx].split(" ")
        ref_word = rng.choice([w for w in words if w.isalpha()] or words)
        if extra_tokens:
            raw_tok = rng.choice(extra_tokens)
            extra = _match_word_case(raw_tok, ref_word) if raw_tok.isalpha() and ref_word.isalpha() else raw_tok
        else:
            full_low = "\n".join(work).lower()
            extra = _clean_fallback_token(ref_word, full_low, rng) or _match_word_case(
                rng.choice(_CLEAN_FALLBACK_TOKENS), ref_word
            )
        ins_w = rng.randint(0, len(words))
        words.insert(ins_w, extra)
        work[idx] = " ".join(words)
        edits.append(f"insert_word:{extra}@L{idx}")

    corrupted = "\n".join(work)
    if corrupted == "\n".join(lines):
        chars = list(work[0])
        alnum_idxs = [i for i, ch in enumerate(chars) if ch.isalnum()]
        if alnum_idxs:
            ci = rng.choice(alnum_idxs)
            ch = chars[ci]
            if ch.isdigit():
                chars[ci] = str((int(ch) + 1) % 10)
            elif ch.isupper():
                chars[ci] = "E" if ch != "E" else "A"
            else:
                chars[ci] = "e" if ch != "e" else "a"
            work[0] = "".join(chars)
        else:
            work[0] = f"{work[0]} {rng.choice(_CLEAN_FALLBACK_TOKENS).lower()}".strip()
        edits.append("fallback_perturb@L0")
        corrupted = "\n".join(work)
    return corrupted, edits
