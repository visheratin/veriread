"""Dynamic OCR & VQA TaskGenerator parameterized by task_complexity in [0.0, 1.0]."""
from __future__ import annotations

import json
import random
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterable, Literal, Mapping

from .dataset import OCRDataset, OCRSample
from .formats import DynamicSchemaSpec, OutputFormat, render_target, sample_dynamic_schema
from .prompts import (
    FILTERED_OCR_PROMPTS,
    FORMAT_JSON_BLOCKS_PROMPTS,
    FORMAT_JSON_CANONICAL_PROMPTS,
    FORMAT_JSON_LINES_PROMPTS,
    FORMAT_JSON_PIXELS_PROMPTS,
    FORMAT_MARKDOWN_PROMPTS,
    FORMAT_PLAIN_TEXT_PROMPTS,
    FORMAT_XML_PROMPTS,
    FULL_OCR_PROMPTS,
    GROUNDED_OCR_PROMPTS,
    NEG_NO_TEXT_PROMPTS,
    NUMERIC_COUNT_ABOVE_PROMPTS,
    NUMERIC_DIFF_PROMPTS,
    NUMERIC_MAX_PROMPTS,
    NUMERIC_MIN_PROMPTS,
    NUMERIC_SUM_PROMPTS,
    OCR_VERIFY_CORRECT_PROMPTS,
    ORIENTATION_TRAP_DIAGNOSE_PROMPTS,
    ORIENTATION_TRAP_OCR_PROMPTS,
    REGION_OCR_PROMPTS,
    RULE_LIMIT_PROMPTS,
    RULE_PROHIBITION_PROMPTS,
    RULE_TIME_PROMPTS,
    SPOT_TEXT_PROMPTS,
    STRICT_SCHEMA_PROMPTS,
    TABLE_ADJACENT_BELOW_PROMPTS,
    TABLE_ADJACENT_RIGHT_PROMPTS,
    TABLE_LOOKUP_PROMPTS,
    TABLE_RELATIONS_JSON_PROMPTS,
    UNIT_TEST_OCR_PROMPTS,
    VQA_COLOR_PROMPTS,
    VQA_COUNT_PROMPTS,
    VQA_GROUNDED_FIRST_QUESTIONS,
    VQA_GROUNDED_LINE_LOOKUP_QUESTIONS,
    VQA_GROUNDED_PROMPTS,
    VQA_GROUNDED_REGION_QUESTIONS,
    VQA_LANGUAGE_PROMPTS,
    VQA_PRESENCE_PROMPTS,
    VQA_READING_ORDER_FIRST_PROMPTS,
    VQA_READING_ORDER_LAST_PROMPTS,
    VQA_SCRIPT_PROMPTS,
    VQA_SPATIAL_ABOVE_PROMPTS,
    VQA_SPATIAL_BELOW_PROMPTS,
    VQA_UNANSWERABLE_JSON_PROMPTS,
    VQA_UNANSWERABLE_PROMPTS,
    PromptSplit,
    pick_prompt,
)
from .schema import OCRAnnotation, Text, TextLine, polygon_to_bbox
from .transforms import (
    VALID_TRANSFORMS,
    ImageTransform,
    transform_annotation,
    transform_image_size,
)
from .verifiers import (
    _CLEAN_FALLBACK_TOKENS,
    _PROHIBITION_PATTERNS,
    _clean_fallback_token,
    _fmt_num,
    _fmt_time_24,
    build_balanced_abstention_qa,
    build_unanswerable_question,
    build_unit_tests,
    corrupt_transcript,
    extract_numeric_reasoning_candidates,
    extract_reliable_rules,
    extract_table_grid,
)

TaskType = Literal[
    "vqa_presence",
    "vqa_count",
    "vqa_reading_order",
    "vqa_spatial",
    "vqa_attribute",
    "vqa_grounded",
    "vqa_numeric_reasoning",
    "vqa_rule_logic",
    "vqa_unanswerable",
    "neg_no_text",
    "full_ocr",
    "unit_test_ocr",
    "table_cell_relation",
    "ocr_verify_correct",
    "orientation_trap",
    "strict_schema_ocr",
    "spot_text",
    "region_ocr",
    "filtered_ocr",
    "grounded_ocr",
]


@dataclass
class TaskSpec:
    task_id: str
    sample_id: str
    code: str
    image_path: str
    image_size: tuple[int, int] | None
    task_type: TaskType
    output_format: OutputFormat
    prompt: str
    image_complexity: float
    task_complexity: float
    target_annotation: OCRAnnotation | None = None
    target_text: str | None = None
    target_vqa: dict[str, Any] | None = None
    dynamic_spec: DynamicSchemaSpec | None = None
    image_transform: ImageTransform | None = None
    json_schema: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_manifest_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "sample_id": self.sample_id,
            "code": self.code,
            "image_path": self.image_path,
            "image_size": list(self.image_size) if self.image_size else None,
            "task_type": self.task_type,
            "output_format": self.output_format,
            "prompt": self.prompt,
            "image_complexity": self.image_complexity,
            "task_complexity": self.task_complexity,
            "target_annotation": self.target_annotation.model_dump(exclude_none=True) if self.target_annotation else None,
            "target_text": self.target_text,
            "target_vqa": self.target_vqa,
            "dynamic_spec": self.dynamic_spec.__dict__ if self.dynamic_spec else None,
            "image_transform": self.image_transform,
            "json_schema": self.json_schema,
            "metadata": self.metadata,
        }

    @classmethod
    def from_manifest_dict(cls, d: dict[str, Any]) -> "TaskSpec":
        ta = OCRAnnotation.model_validate(d["target_annotation"]) if d.get("target_annotation") else None
        ds = DynamicSchemaSpec(**d["dynamic_spec"]) if d.get("dynamic_spec") else None
        sz = tuple(d["image_size"]) if d.get("image_size") else None
        return cls(
            task_id=d["task_id"],
            sample_id=d["sample_id"],
            code=d["code"],
            image_path=d["image_path"],
            image_size=sz,  # type: ignore[arg-type]
            task_type=d["task_type"],
            output_format=d["output_format"],
            prompt=d["prompt"],
            image_complexity=float(d["image_complexity"]),
            task_complexity=float(d["task_complexity"]),
            target_annotation=ta,
            target_text=d.get("target_text"),
            target_vqa=d.get("target_vqa"),
            dynamic_spec=ds,
            image_transform=d.get("image_transform"),
            json_schema=d.get("json_schema"),
            metadata=d.get("metadata") or {},
        )


_NEGATIVE_DECOYS = [
    "CONFIDENTIAL DRAFT", "EXIT ONLY", "WARNING HIGH VOLTAGE",
    "INVOICE #99421", "PLATFORM 7B", "RESERVED PARKING", "DO NOT ENTER",
]

_WORD_TOKEN_RE = re.compile(r"[^\s,.;:!?()\[\]\"']+")


def _infer_script_from_text(text: str) -> str | None:
    """Lightweight Unicode script inference fallback when obj.script is omitted."""
    counts: Counter[str] = Counter()
    for ch in text:
        o = ord(ch)
        if 0x0041 <= o <= 0x024F:
            counts["Latn"] += 1
        elif 0x0400 <= o <= 0x04FF:
            counts["Cyrl"] += 1
        elif 0x0600 <= o <= 0x06FF or 0x0750 <= o <= 0x077F:
            counts["Arab"] += 1
        elif 0x0590 <= o <= 0x05FF:
            counts["Hebr"] += 1
        elif 0x0900 <= o <= 0x097F:
            counts["Deva"] += 1
        elif 0x0E00 <= o <= 0x0E7F:
            counts["Thai"] += 1
        elif 0xAC00 <= o <= 0xD7AF:
            counts["Hang"] += 1
        elif 0x3040 <= o <= 0x30FF:
            counts["Jpan"] += 1
        elif 0x4E00 <= o <= 0x9FFF:
            counts["Hans"] += 1
    return counts.most_common(1)[0][0] if counts else None


def _sample_lang_script(sample: OCRSample) -> tuple[str | None, str | None]:
    langs: Counter[str] = Counter()
    scripts: Counter[str] = Counter()
    all_txt: list[str] = []
    for obj in sample.annotation.objects:
        if obj.language:
            langs[obj.language.lower().split("-")[0]] += len(obj.lines) or 1
        if obj.script:
            scripts[obj.script] += len(obj.lines) or 1
        if not obj.script:
            for ln in obj.lines[:3]:
                if ln.text:
                    all_txt.append(ln.text)
    dom_lang = langs.most_common(1)[0][0] if langs else None
    dom_script = scripts.most_common(1)[0][0] if scripts else (_infer_script_from_text(" ".join(all_txt)) if all_txt else None)
    return dom_lang, dom_script


class NegativeLinePool:
    """Cross-image real-line and real-token pool indexed by (category, language, script).

    Produces realistic, correctly-spelled negatives drawn from other images in the same
    category and language/script so text-only classifiers cannot detect absent queries.
    """

    def __init__(self, samples: Iterable[OCRSample], max_per_sample: int = 8) -> None:
        self.lines_by_code_lang: dict[tuple[str, str], list[tuple[str, str]]] = {}
        self.lines_by_code_script: dict[tuple[str, str], list[tuple[str, str]]] = {}
        self.lines_by_code: dict[str, list[tuple[str, str]]] = {}
        self.lines_by_lang: dict[str, list[tuple[str, str]]] = {}
        self.lines_by_script: dict[str, list[tuple[str, str]]] = {}
        self.all_lines: list[tuple[str, str]] = []

        self.toks_by_code_lang: dict[tuple[str, str], list[tuple[str, str]]] = {}
        self.toks_by_code_script: dict[tuple[str, str], list[tuple[str, str]]] = {}
        self.toks_by_code: dict[str, list[tuple[str, str]]] = {}
        self.toks_by_lang: dict[str, list[tuple[str, str]]] = {}
        self.toks_by_script: dict[str, list[tuple[str, str]]] = {}
        self.all_toks: list[tuple[str, str]] = []

        for s in samples:
            sid = s.sample_id
            code = s.code
            lang, script = _sample_lang_script(s)
            raw_lines = [
                ln.text.strip()
                for _, _, ln in s.annotation.all_lines(include_illegible_empty=False)
                if 3 <= len((ln.text or "").strip()) <= 80
            ]
            if not raw_lines:
                continue
            step = max(1, len(raw_lines) // max_per_sample)
            chosen_lines = raw_lines[::step][:max_per_sample]
            for txt in chosen_lines:
                entry = (sid, txt)
                self.all_lines.append(entry)
                self.lines_by_code.setdefault(code, []).append(entry)
                if lang:
                    self.lines_by_code_lang.setdefault((code, lang), []).append(entry)
                    self.lines_by_lang.setdefault(lang, []).append(entry)
                if script:
                    self.lines_by_code_script.setdefault((code, script), []).append(entry)
                    self.lines_by_script.setdefault(script, []).append(entry)

            seen_toks: set[str] = set()
            toks_added = 0
            for txt in chosen_lines:
                for w in _WORD_TOKEN_RE.findall(txt):
                    if len(w) < 4 or w.lower() in seen_toks:
                        continue
                    seen_toks.add(w.lower())
                    tentry = (sid, w)
                    self.all_toks.append(tentry)
                    self.toks_by_code.setdefault(code, []).append(tentry)
                    if lang:
                        self.toks_by_code_lang.setdefault((code, lang), []).append(tentry)
                        self.toks_by_lang.setdefault(lang, []).append(tentry)
                    if script:
                        self.toks_by_code_script.setdefault((code, script), []).append(tentry)
                        self.toks_by_script.setdefault(script, []).append(tentry)
                    toks_added += 1
                    if toks_added >= max_per_sample:
                        break
                if toks_added >= max_per_sample:
                    break

    @staticmethod
    def _pick_from_buckets(
        buckets: list[list[tuple[str, str]] | None],
        sample_id: str,
        rng: random.Random,
        prefer_len: int | None,
        forbid_text_lower: str,
    ) -> str | None:
        for bucket in buckets:
            if not bucket:
                continue
            n = len(bucket)
            if prefer_len and prefer_len >= 3:
                lo = max(3, int(prefer_len * 0.4))
                hi = max(lo + 4, int(prefer_len * 2.5))
                for _ in range(min(18, n * 2)):
                    other_sid, txt = bucket[rng.randrange(n)]
                    if other_sid != sample_id and lo <= len(txt) <= hi and txt.lower() not in forbid_text_lower:
                        return txt
            for _ in range(min(18, n * 2)):
                other_sid, txt = bucket[rng.randrange(n)]
                if other_sid != sample_id and txt.lower() not in forbid_text_lower:
                    return txt
        return None

    def sample_negative_line(
        self,
        sample: OCRSample,
        rng: random.Random,
        *,
        prefer_len: int | None = None,
        forbid_text_lower: str = "",
    ) -> str | None:
        lang, script = _sample_lang_script(sample)
        buckets = [
            self.lines_by_code_lang.get((sample.code, lang)) if lang else None,
            self.lines_by_code_script.get((sample.code, script)) if script else None,
            self.lines_by_code.get(sample.code),
            self.lines_by_lang.get(lang) if lang else None,
            self.lines_by_script.get(script) if script else None,
            self.all_lines,
        ]
        return self._pick_from_buckets(buckets, sample.sample_id, rng, prefer_len, forbid_text_lower)

    def sample_negative_token(
        self,
        sample: OCRSample,
        rng: random.Random,
        *,
        prefer_len: int | None = None,
        forbid_text_lower: str = "",
    ) -> str | None:
        lang, script = _sample_lang_script(sample)
        buckets = [
            self.toks_by_code_lang.get((sample.code, lang)) if lang else None,
            self.toks_by_code_script.get((sample.code, script)) if script else None,
            self.toks_by_code.get(sample.code),
            self.toks_by_lang.get(lang) if lang else None,
            self.toks_by_script.get(script) if script else None,
            self.all_toks,
        ]
        return self._pick_from_buckets(buckets, sample.sample_id, rng, prefer_len, forbid_text_lower)


def _clean_fallback_negative_line(
    lines: list[str],
    full_low: str,
    rng: random.Random,
) -> str:
    """Fallback when no multi-image NegativeLinePool is available: build a realistic,
    correctly-spelled absent line (never character-corrupted typos)."""
    if lines:
        for _ in range(12):
            base = rng.choice(lines)
            chars = list(base)
            digit_idxs = [i for i, c in enumerate(chars) if c.isdigit()]
            if digit_idxs:
                for i in rng.sample(digit_idxs, k=min(len(digit_idxs), rng.randint(1, 3))):
                    chars[i] = str((int(chars[i]) + rng.randint(1, 8)) % 10)
                cand = "".join(chars).strip()
                if cand and cand.lower() not in full_low and cand not in _NEGATIVE_DECOYS:
                    return cand
            words = re.findall(r"[A-Za-z]{4,}", base)
            if words:
                cand = base
                for w in rng.sample(words, k=min(len(words), rng.randint(1, 2))):
                    rep = _clean_fallback_token(w, full_low, rng)
                    if rep:
                        cand = cand.replace(w, rep, 1)
                cand = cand.strip()
                if cand and cand.lower() not in full_low and cand not in _NEGATIVE_DECOYS:
                    return cand
    for _ in range(12):
        w1, w2 = rng.sample(_CLEAN_FALLBACK_TOKENS, 2)
        cand = f"{w1} {w2}" if rng.random() < 0.7 else f"{w1} {rng.randint(10, 999)}"
        if cand.lower() not in full_low:
            return cand
    return f"{rng.choice(_CLEAN_FALLBACK_TOKENS)} {rng.randint(100, 999)}"


def _color_family(hex_c: str) -> str:
    h = hex_c.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    mx, mn = max(r, g, b), min(r, g, b)
    if mx < 55:
        return "black"
    if mn > 205 and (mx - mn) < 35:
        return "white"
    if (mx - mn) < 28:
        return "gray"
    if r >= g and r >= b:
        if g > 160 and b < 90:
            return "yellow"
        if g > 100 and b < 90:
            return "orange"
        return "red"
    if g >= r and g >= b:
        return "green"
    return "blue"


def _sub_annotation_in_box(ann: OCRAnnotation, box: tuple[float, float, float, float]) -> OCRAnnotation:
    x0, y0, x1, y1 = box
    out_objs: list[Text] = []
    for obj in ann.objects:
        kept_lines = []
        for ln in obj.lines:
            bb = polygon_to_bbox(ln.polygon)
            if not bb:
                continue
            cx = 0.5 * (bb[0] + bb[2])
            cy = 0.5 * (bb[1] + bb[3])
            if x0 <= cx <= x1 and y0 <= cy <= y1:
                kept_lines.append(ln)
        if kept_lines:
            out_objs.append(Text(
                description=obj.description,
                type=obj.type,
                language=obj.language,
                script=obj.script,
                colors=obj.colors,
                lines=kept_lines,
                style=obj.style,
            ))
    return OCRAnnotation(objects=out_objs, no_text=(len(out_objs) == 0))


def _format_instruction(
    fmt: OutputFormat,
    img_size: tuple[int, int] | None,
    dspec: DynamicSchemaSpec | None,
    rng: random.Random | None = None,
    split: PromptSplit = "train",
) -> str:
    r = rng if rng is not None else random.Random(0)
    if fmt == "plain_text":
        return pick_prompt(FORMAT_PLAIN_TEXT_PROMPTS, r, split=split)
    if fmt == "markdown":
        return pick_prompt(FORMAT_MARKDOWN_PROMPTS, r, split=split)
    if fmt == "xml_tagged":
        return pick_prompt(FORMAT_XML_PROMPTS, r, split=split)
    if fmt == "json_lines":
        return pick_prompt(FORMAT_JSON_LINES_PROMPTS, r, split=split)
    if fmt == "json_blocks":
        return pick_prompt(FORMAT_JSON_BLOCKS_PROMPTS, r, split=split)
    if fmt == "json_pixels":
        w, h = img_size if img_size else (1000, 1000)
        return pick_prompt(FORMAT_JSON_PIXELS_PROMPTS, r, split=split, w=w, h=h)
    if fmt == "json_dynamic" and dspec:
        return dspec.prompt_description(img_size, rng=r, split=split)
    if fmt == "json_canonical":
        return pick_prompt(FORMAT_JSON_CANONICAL_PROMPTS, r, split=split) + " (Coordinates must be 0.0–100.0 percentages, NOT 0–1000.)"
    return "Return ONLY the concise final answer."


def sync_task_pixel_size(task: TaskSpec, sent_size: tuple[int, int]) -> TaskSpec:
    """
    Keep pixel-coordinate tasks aligned with the actual resized image dimensions sent to the VLM.

    Inkling 2 and other native-pixel VLMs measure 1:1 physical pixels on the input image tensor
    they receive. When an adapter downscales an image (e.g. `max_image_side=1600`), this helper
    updates `task.image_size`, the WxH bounds & embedded JSON Schema in `task.prompt`,
    `task.json_schema`, and `task.target_text` so prompting, schema validation, and reward
    unscaling all use `sent_size`.
    """
    uses_pixels = task.output_format == "json_pixels" or (
        task.dynamic_spec is not None and task.dynamic_spec.coord_scale == "pixel"
    )
    if not uses_pixels or not sent_size:
        return task
    w1, h1 = int(sent_size[0]), int(sent_size[1])
    same_size = task.image_size is not None and tuple(task.image_size) == (w1, h1)
    has_dims_in_prompt = f"{w1}x{h1}" in task.prompt
    if same_size and has_dims_in_prompt:
        return task

    from dataclasses import replace

    new_prompt = task.prompt
    new_schema = task.json_schema
    if new_schema is not None and task.dynamic_spec is not None:
        old_schema_str = json.dumps(new_schema, indent=2)
        new_schema = task.dynamic_spec.to_json_schema((w1, h1))
        if old_schema_str in new_prompt:
            new_prompt = new_prompt.replace(old_schema_str, json.dumps(new_schema, indent=2))

    orig_dims: list[tuple[int, int]] = []
    if task.image_size is not None and not same_size:
        orig_dims.append((int(task.image_size[0]), int(task.image_size[1])))
    elif task.image_size is None and task.output_format == "json_pixels" and (w1, h1) != (1000, 1000):
        orig_dims.append((1000, 1000))

    for w0, h0 in orig_dims:
        replacements = [
            (f"{w0}x{h0}", f"{w1}x{h1}"),
            (f"0..{w0}", f"0..{w1}"),
            (f"0..{h0}", f"0..{h1}"),
            (f"[0, {w0}]", f"[0, {w1}]"),
            (f"[0, {h0}]", f"[0, {h1}]"),
            (f"0–{w0}", f"0–{w1}"),
            (f"0–{h0}", f"0–{h1}"),
        ]
        for old, new in replacements:
            new_prompt = new_prompt.replace(old, new)

    if f"{w1}x{h1}" not in new_prompt:
        new_prompt = f"{new_prompt}\nImage dimensions: {w1}x{h1} pixels (x in 0..{w1}, y in 0..{h1})."

    new_target_text = task.target_text
    if task.target_annotation is not None and not same_size:
        new_target_text = render_target(
            task.target_annotation,
            task.output_format,
            (w1, h1),
            task.dynamic_spec,
        )

    return replace(
        task,
        image_size=(w1, h1),
        prompt=new_prompt,
        json_schema=new_schema,
        target_text=new_target_text,
    )


class TaskGenerator:
    """
    Generates verifiable OCR & VQA tasks from a canonical OCRSample, controlled smoothly by
    `task_complexity` in [0.0, 1.0]:
      - 0.00..0.20 (Tier 1): simple VQA (presence, count, first/last line, unanswerable), neg_no_text
      - 0.20..0.40 (Tier 2): plain_text/json_lines full OCR, unit_test_ocr, spot_text, unanswerable, numeric/rule VQA
      - 0.40..0.60 (Tier 3): markdown/xml full OCR, region_ocr, filtered_ocr, vqa_grounded, spatial/attribute/numeric/rule VQA, table_cell_relation, ocr_verify_correct
      - 0.60..0.80 (Tier 4): json_blocks/json_dynamic/strict_schema_ocr, orientation_trap, ocr_verify_correct, table_cell_relation, vqa_grounded, spot_text
      - 0.80..1.00 (Tier 5): full canonical OCRAnnotation, strict_schema_ocr, orientation_trap, grounded_ocr, unit_test_ocr
    """

    def __init__(
        self,
        dataset: OCRDataset | Iterable[OCRSample] | None = None,
        negative_pool: NegativeLinePool | None = None,
        prompt_split: PromptSplit = "train",
    ) -> None:
        self.prompt_split: PromptSplit = prompt_split
        if negative_pool is not None:
            self.negative_pool: NegativeLinePool | None = negative_pool
        elif isinstance(dataset, OCRDataset):
            cached = getattr(dataset, "_negative_pool_cache", None)
            if cached is None:
                cached = NegativeLinePool(dataset.samples)
                setattr(dataset, "_negative_pool_cache", cached)
            self.negative_pool = cached
        elif dataset is not None:
            self.negative_pool = NegativeLinePool(dataset)
        else:
            self.negative_pool = None

    def generate(
        self,
        sample: OCRSample,
        task_complexity: float,
        rng: random.Random,
        forced_task_type: TaskType | None = None,
        forced_format: OutputFormat | None = None,
        single_turn: bool = False,
        prompt_split: PromptSplit | None = None,
        task_type_weights: Mapping[str, float] | None = None,
    ) -> TaskSpec:
        split: PromptSplit = prompt_split or self.prompt_split
        tc = max(0.0, min(1.0, float(task_complexity)))
        ann = sample.annotation
        w = sample.meta.get("width")
        h = sample.meta.get("height")
        img_size = (int(w), int(h)) if w and h else None
        tid = f"{sample.sample_id}__tc{int(round(tc*100)):03d}__{rng.randint(100000, 999999)}"

        # Explicit no-text image
        if ann.no_text or not ann.all_lines():
            if forced_task_type == "vqa_unanswerable":
                spec = self._make_vqa_unanswerable(tid, sample, img_size, tc, rng, split)
            elif forced_task_type == "vqa_presence" or (forced_task_type is None and tc < 0.35 and rng.random() < 0.5):
                neg_q = (
                    self.negative_pool.sample_negative_line(sample, rng, forbid_text_lower="")
                    if self.negative_pool is not None
                    else None
                ) or _clean_fallback_negative_line([], "", rng)
                spec = TaskSpec(
                    task_id=tid, sample_id=sample.sample_id, code=sample.code,
                    image_path=str(sample.image_path), image_size=img_size,
                    task_type="vqa_presence", output_format="vqa_short",
                    prompt=pick_prompt(VQA_PRESENCE_PROMPTS, rng, split=split, q=neg_q),
                    image_complexity=sample.complexity.score, task_complexity=tc,
                    target_vqa={"kind": "yes_no", "answer": "no"},
                )
            else:
                fmt: OutputFormat = forced_format or ("json_canonical" if tc >= 0.7 else "plain_text")
                spec = TaskSpec(
                    task_id=tid, sample_id=sample.sample_id, code=sample.code,
                    image_path=str(sample.image_path), image_size=img_size,
                    task_type="neg_no_text", output_format=fmt,
                    prompt=f"{pick_prompt(NEG_NO_TEXT_PROMPTS, rng, split=split)}\n{_format_instruction(fmt, img_size, None, rng, split)}",
                    image_complexity=sample.complexity.score, task_complexity=tc,
                    target_annotation=OCRAnnotation(objects=[], no_text=True),
                    target_text=render_target(OCRAnnotation(objects=[], no_text=True), fmt, img_size),
                )
            if single_turn:
                spec.metadata["single_turn"] = True
            return spec

        task_type = forced_task_type or self._pick_task_type(
            sample, tc, rng, single_turn=single_turn, task_type_weights=task_type_weights
        )

        dispatch = {
            "vqa_presence": lambda: self._make_vqa_presence(tid, sample, img_size, tc, rng, split),
            "vqa_count": lambda: self._make_vqa_count(tid, sample, img_size, tc, rng, split),
            "vqa_reading_order": lambda: self._make_vqa_reading_order(tid, sample, img_size, tc, rng, split),
            "vqa_spatial": lambda: self._make_vqa_spatial(tid, sample, img_size, tc, rng, split),
            "vqa_attribute": lambda: self._make_vqa_attribute(tid, sample, img_size, tc, rng, split),
            "vqa_grounded": lambda: self._make_vqa_grounded(tid, sample, img_size, tc, rng, split),
            "vqa_numeric_reasoning": lambda: self._make_vqa_numeric_reasoning(tid, sample, img_size, tc, rng, split),
            "vqa_rule_logic": lambda: self._make_vqa_rule_logic(tid, sample, img_size, tc, rng, split),
            "vqa_unanswerable": lambda: self._make_vqa_unanswerable(tid, sample, img_size, tc, rng, split),
            "unit_test_ocr": lambda: self._make_unit_test_ocr(tid, sample, img_size, tc, rng, forced_format, split),
            "table_cell_relation": lambda: self._make_table_cell_relation(tid, sample, img_size, tc, rng, split),
            "ocr_verify_correct": lambda: self._make_ocr_verify_correct(tid, sample, img_size, tc, rng, split),
            "orientation_trap": lambda: self._make_orientation_trap(tid, sample, img_size, tc, rng, forced_format, split),
            "strict_schema_ocr": lambda: self._make_strict_schema_ocr(tid, sample, img_size, tc, rng, split),
            "spot_text": lambda: self._make_spot_text(tid, sample, img_size, tc, rng, split),
            "region_ocr": lambda: self._make_region_ocr(tid, sample, img_size, tc, rng, forced_format, split),
            "filtered_ocr": lambda: self._make_filtered_ocr(tid, sample, img_size, tc, rng, forced_format, split),
            "grounded_ocr": lambda: self._make_grounded_ocr(tid, sample, img_size, tc, rng, forced_format, split),
            "full_ocr": lambda: self._make_full_ocr(tid, sample, img_size, tc, rng, forced_format, single_turn=single_turn, split=split),
        }
        spec = dispatch.get(task_type, dispatch["full_ocr"])()
        if (
            spec.target_annotation is None or spec.task_type in ("spot_text", "filtered_ocr")
        ) and "gt_boxes_norm100" not in spec.metadata:
            src_ann = transform_annotation(sample.annotation, spec.image_transform) if spec.image_transform else sample.annotation
            gt_boxes = [
                list(bb)
                for _, _, ln in src_ann.all_lines()
                if (bb := polygon_to_bbox(ln.polygon)) is not None
            ]
            if gt_boxes:
                spec.metadata["gt_boxes_norm100"] = gt_boxes
        if single_turn:
            spec.metadata["single_turn"] = True
        return spec

    def _pick_task_type(
        self,
        sample: OCRSample,
        tc: float,
        rng: random.Random,
        single_turn: bool = False,
        task_type_weights: Mapping[str, float] | None = None,
    ) -> TaskType:
        def _choose(pool: list[TaskType]) -> TaskType:
            if not task_type_weights:
                return rng.choice(pool)
            weights = [max(1e-6, float(task_type_weights.get(t, 1.0))) for t in pool]
            return rng.choices(pool, weights=weights, k=1)[0]

        has_num = bool(extract_numeric_reasoning_candidates(sample.annotation))
        has_rule = bool(extract_reliable_rules(sample.annotation))
        has_table = extract_table_grid(sample.annotation) is not None

        if single_turn:
            # Direct single-pass OCR/document-parsing & VQA pool (no orientation_trap; heavy Markdown/plain OCR)
            if tc < 0.35:
                pool: list[TaskType] = [
                    "full_ocr", "full_ocr", "full_ocr",
                    "unit_test_ocr", "vqa_reading_order", "spot_text", "vqa_count",
                ]
            elif tc < 0.70:
                pool = [
                    "full_ocr", "full_ocr", "full_ocr",
                    "unit_test_ocr", "ocr_verify_correct", "grounded_ocr",
                    "vqa_grounded", "vqa_reading_order", "vqa_spatial", "filtered_ocr",
                ]
            else:
                pool = [
                    "full_ocr", "full_ocr", "full_ocr",
                    "grounded_ocr", "grounded_ocr", "strict_schema_ocr",
                    "ocr_verify_correct", "unit_test_ocr", "vqa_grounded",
                ]
            if has_num:
                pool.extend(["vqa_numeric_reasoning", "vqa_numeric_reasoning"])
            if has_rule:
                pool.append("vqa_rule_logic")
            if has_table:
                pool.extend(["table_cell_relation", "table_cell_relation"])
            return _choose(pool)

        if tc < 0.20:
            pool = ["vqa_count", "vqa_reading_order", "vqa_presence", "vqa_unanswerable"]
        elif tc < 0.40:
            pool = ["full_ocr", "full_ocr", "unit_test_ocr", "spot_text", "vqa_reading_order", "vqa_grounded"]
            if rng.random() < 0.12:
                pool.append("vqa_presence")
            if rng.random() < 0.12:
                pool.append("vqa_unanswerable")
            if has_num:
                pool.extend(["vqa_numeric_reasoning", "vqa_numeric_reasoning"])
            if has_rule:
                pool.append("vqa_rule_logic")
        elif tc < 0.60:
            pool = [
                "full_ocr", "unit_test_ocr", "region_ocr", "filtered_ocr",
                "vqa_spatial", "vqa_attribute", "vqa_grounded", "vqa_grounded",
                "ocr_verify_correct", "spot_text", "orientation_trap",
            ]
            if rng.random() < 0.10:
                pool.append("vqa_unanswerable")
            if has_num:
                pool.extend(["vqa_numeric_reasoning", "vqa_numeric_reasoning"])
            if has_rule:
                pool.append("vqa_rule_logic")
            if has_table:
                pool.extend(["table_cell_relation", "table_cell_relation"])
        elif tc < 0.80:
            pool = [
                "grounded_ocr", "grounded_ocr", "strict_schema_ocr", "strict_schema_ocr",
                "orientation_trap", "orientation_trap",
                "ocr_verify_correct", "vqa_grounded", "vqa_grounded",
                "unit_test_ocr", "full_ocr", "spot_text", "filtered_ocr", "region_ocr",
            ]
            if has_num:
                pool.extend(["vqa_numeric_reasoning", "vqa_numeric_reasoning"])
            if has_rule:
                pool.append("vqa_rule_logic")
            if has_table:
                pool.extend(["table_cell_relation", "table_cell_relation"])
        else:
            pool = [
                "grounded_ocr", "grounded_ocr", "strict_schema_ocr", "strict_schema_ocr",
                "orientation_trap", "orientation_trap", "ocr_verify_correct",
                "vqa_grounded", "vqa_grounded", "full_ocr", "unit_test_ocr",
            ]
            if has_num:
                pool.append("vqa_numeric_reasoning")
            if has_table:
                pool.extend(["table_cell_relation", "table_cell_relation"])
        return _choose(pool)

    # ---- Classic VQA (now with diverse prompt pools & cross-image real negatives) ----

    def _make_vqa_presence(
        self, tid: str, sample: OCRSample, img_size, tc: float, rng: random.Random, split: PromptSplit = "train"
    ) -> TaskSpec:
        line_items = [
            (ln.text.strip(), polygon_to_bbox(ln.polygon))
            for _, _, ln in sample.annotation.all_lines()
            if len(ln.text.strip()) >= 3
        ]
        lines = [t for t, _ in line_items]
        positive = bool(lines) and (rng.random() < 0.55)
        pres_meta: dict[str, Any] = {}
        if positive:
            q_str = rng.choice(lines)
            ans = "yes"
            ev_boxes = [list(bb) for t, bb in line_items if t == q_str and bb is not None]
            if ev_boxes:
                pres_meta["evidence_boxes_norm100"] = ev_boxes
        else:
            full_low = "\n".join(lines).lower()
            ref_len = len(rng.choice(lines)) if lines else None
            q_str = (
                self.negative_pool.sample_negative_line(
                    sample, rng, prefer_len=ref_len, forbid_text_lower=full_low
                )
                if self.negative_pool is not None
                else None
            ) or _clean_fallback_negative_line(lines, full_low, rng)
            ans = "no"
        return TaskSpec(
            task_id=tid, sample_id=sample.sample_id, code=sample.code,
            image_path=str(sample.image_path), image_size=img_size,
            task_type="vqa_presence", output_format="vqa_short",
            prompt=pick_prompt(VQA_PRESENCE_PROMPTS, rng, split=split, q=q_str),
            image_complexity=sample.complexity.score, task_complexity=tc,
            target_vqa={"kind": "yes_no", "answer": ans},
            metadata=pres_meta,
        )

    def _make_vqa_count(
        self, tid: str, sample: OCRSample, img_size, tc: float, rng: random.Random, split: PromptSplit = "train"
    ) -> TaskSpec:
        n_blocks = len(sample.annotation.objects)
        n_lines = len(sample.annotation.all_lines())
        ask_lines = rng.random() < 0.5
        noun = "readable text lines" if ask_lines else "distinct text blocks"
        ans = n_lines if ask_lines else n_blocks
        return TaskSpec(
            task_id=tid, sample_id=sample.sample_id, code=sample.code,
            image_path=str(sample.image_path), image_size=img_size,
            task_type="vqa_count", output_format="vqa_short",
            prompt=pick_prompt(VQA_COUNT_PROMPTS, rng, split=split, noun=noun),
            image_complexity=sample.complexity.score, task_complexity=tc,
            target_vqa={"kind": "int", "answer": ans, "tol": max(1, int(round(ans * 0.1)))},
        )

    def _make_vqa_reading_order(
        self, tid: str, sample: OCRSample, img_size, tc: float, rng: random.Random, split: PromptSplit = "train"
    ) -> TaskSpec:
        is_clean_doc = sample.code.startswith("A") and len(sample.annotation.objects) <= 3
        lines_with_bb = [
            (ln.text.strip(), polygon_to_bbox(ln.polygon))
            for _, _, ln in sample.annotation.all_lines(include_illegible_empty=False)
            if ln.text.strip()
        ]
        if not lines_with_bb or not is_clean_doc:
            return self._make_spot_text(tid, sample, img_size, tc, rng, split) if lines_with_bb else self._make_vqa_count(tid, sample, img_size, tc, rng, split)

        def _is_good_boundary(txt: str, bb: tuple[float, float, float, float] | None) -> bool:
            if len(txt) < 5:
                return False
            if txt.replace(".", "").replace("-", "").replace(" ", "").isdigit():
                return False
            if bb is not None and (bb[3] - bb[1]) < 1.5:
                return False
            return True

        cands: list[tuple[bool, str, tuple[float, float, float, float] | None]] = []
        if _is_good_boundary(lines_with_bb[0][0], lines_with_bb[0][1]):
            cands.append((True, lines_with_bb[0][0], lines_with_bb[0][1]))
        if len(lines_with_bb) > 1 and _is_good_boundary(lines_with_bb[-1][0], lines_with_bb[-1][1]):
            cands.append((False, lines_with_bb[-1][0], lines_with_bb[-1][1]))
        if not cands:
            return self._make_spot_text(tid, sample, img_size, tc, rng, split)

        ask_first, ans, ans_bb = rng.choice(cands)
        prompt = pick_prompt(
            VQA_READING_ORDER_FIRST_PROMPTS if ask_first else VQA_READING_ORDER_LAST_PROMPTS,
            rng,
            split=split,
        )
        ro_meta: dict[str, Any] = {"evidence_box_norm100": list(ans_bb)} if ans_bb else {}
        return TaskSpec(
            task_id=tid, sample_id=sample.sample_id, code=sample.code,
            image_path=str(sample.image_path), image_size=img_size,
            task_type="vqa_reading_order", output_format="vqa_short",
            prompt=prompt,
            image_complexity=sample.complexity.score, task_complexity=tc,
            target_vqa={"kind": "text", "answer": ans},
            metadata=ro_meta,
        )

    def _make_vqa_spatial(
        self, tid: str, sample: OCRSample, img_size, tc: float, rng: random.Random, split: PromptSplit = "train"
    ) -> TaskSpec:
        items = [
            (ln.text.strip(), polygon_to_bbox(ln.polygon))
            for _, _, ln in sample.annotation.all_lines(include_illegible_empty=False)
            if ln.text.strip() and ln.polygon
        ]
        if len(items) < 2:
            return self._make_region_ocr(tid, sample, img_size, tc, rng, None, split)

        text_counts = Counter(t for t, _ in items)
        pairs: list[tuple[str, str, float, tuple[float, float, float, float], tuple[float, float, float, float]]] = []
        for i, (t1, b1) in enumerate(items):
            if text_counts[t1] != 1 or len(t1) < 3 or not b1 or (b1[3] - b1[1]) < 1.2:
                continue
            w1 = max(1e-3, b1[2] - b1[0])
            below_cands: list[tuple[float, str, tuple[float, float, float, float]]] = []
            for j, (t2, b2) in enumerate(items):
                if i == j or t1 == t2 or not b2 or len(t2) < 3 or (b2[3] - b2[1]) < 1.2:
                    continue
                w2 = max(1e-3, b2[2] - b2[0])
                x_ov = min(b1[2], b2[2]) - max(b1[0], b2[0])
                gap = b2[1] - b1[3]
                if x_ov >= 0.50 * min(w1, w2) and 0.0 < gap < 10.0:
                    below_cands.append((gap, t2, b2))
            if not below_cands:
                continue
            below_cands.sort(key=lambda x: x[0])
            if len(below_cands) >= 2 and (below_cands[1][0] - below_cands[0][0]) < 3.0:
                continue
            if text_counts[below_cands[0][1]] == 1:
                pairs.append((t1, below_cands[0][1], below_cands[0][0], b1, below_cands[0][2]))

        if not pairs:
            return self._make_region_ocr(tid, sample, img_size, tc, rng, None, split)
        pairs.sort(key=lambda x: x[2])
        top_txt, bot_txt, _, top_bb, bot_bb = rng.choice(pairs[: max(1, len(pairs) // 2)])
        ask_below = rng.random() < 0.65
        if ask_below:
            prompt = pick_prompt(VQA_SPATIAL_BELOW_PROMPTS, rng, split=split, anchor=top_txt)
            ans = bot_txt
        else:
            prompt = pick_prompt(VQA_SPATIAL_ABOVE_PROMPTS, rng, split=split, anchor=bot_txt)
            ans = top_txt
        return TaskSpec(
            task_id=tid, sample_id=sample.sample_id, code=sample.code,
            image_path=str(sample.image_path), image_size=img_size,
            task_type="vqa_spatial", output_format="vqa_short",
            prompt=prompt,
            image_complexity=sample.complexity.score, task_complexity=tc,
            target_vqa={"kind": "text", "answer": ans},
            metadata={"evidence_boxes_norm100": [list(top_bb), list(bot_bb)]},
        )

    def _make_vqa_attribute(
        self, tid: str, sample: OCRSample, img_size, tc: float, rng: random.Random, split: PromptSplit = "train"
    ) -> TaskSpec:
        cands = []
        for obj in sample.annotation.objects:
            for ln in obj.lines:
                txt = (ln.text or "").strip()
                if len(txt) < 2:
                    continue
                bb = polygon_to_bbox(ln.polygon)
                cols = obj.effective_line_colors(ln)
                if cols:
                    cands.append(("color", txt, cols[0], bb))
                if obj.script:
                    cands.append(("script", txt, obj.script, bb))
                if obj.language:
                    cands.append(("language", txt, obj.language, bb))
        if not cands:
            return self._make_spot_text(tid, sample, img_size, tc, rng, split)
        kind, txt, val, bb = rng.choice(cands)
        attr_meta: dict[str, Any] = {"evidence_box_norm100": list(bb)} if bb else {}
        if kind == "color":
            return TaskSpec(
                task_id=tid, sample_id=sample.sample_id, code=sample.code,
                image_path=str(sample.image_path), image_size=img_size,
                task_type="vqa_attribute", output_format="vqa_short",
                prompt=pick_prompt(VQA_COLOR_PROMPTS, rng, split=split, txt=txt),
                image_complexity=sample.complexity.score, task_complexity=tc,
                target_vqa={"kind": "color", "answer": val, "family": _color_family(val)},
                metadata=attr_meta,
            )
        if kind == "script":
            return TaskSpec(
                task_id=tid, sample_id=sample.sample_id, code=sample.code,
                image_path=str(sample.image_path), image_size=img_size,
                task_type="vqa_attribute", output_format="vqa_short",
                prompt=pick_prompt(VQA_SCRIPT_PROMPTS, rng, split=split, txt=txt),
                image_complexity=sample.complexity.score, task_complexity=tc,
                target_vqa={"kind": "exact_ci", "answer": val},
                metadata=attr_meta,
            )
        return TaskSpec(
            task_id=tid, sample_id=sample.sample_id, code=sample.code,
            image_path=str(sample.image_path), image_size=img_size,
            task_type="vqa_attribute", output_format="vqa_short",
            prompt=pick_prompt(VQA_LANGUAGE_PROMPTS, rng, split=split, txt=txt),
            image_complexity=sample.complexity.score, task_complexity=tc,
            target_vqa={"kind": "exact_ci", "answer": val},
            metadata=attr_meta,
        )

    # ---- Phase 2 New Tasks ----

    def _make_vqa_grounded(
        self, tid: str, sample: OCRSample, img_size, tc: float, rng: random.Random, split: PromptSplit = "train"
    ) -> TaskSpec:
        """Provenance-grounded VQA: unambiguous question + tight [0, 1000] evidence_box."""
        raw_items = [
            (obj, ln.text.strip(), polygon_to_bbox(ln.polygon))
            for _, obj, ln in sample.annotation.all_lines(include_illegible_empty=False)
            if ln.text.strip() and ln.polygon
        ]
        items = [
            (obj, txt, bb)
            for obj, txt, bb in raw_items
            if bb is not None and len(txt) >= 3 and (bb[3] - bb[1]) >= 1.2 and (bb[2] - bb[0]) >= 2.0
        ]
        if not items:
            items = [(obj, txt, bb) for obj, txt, bb in raw_items if bb is not None]
        if not items:
            return self._make_region_ocr(tid, sample, img_size, tc, rng, None, split)

        text_counts = Counter(txt for _, txt, _ in items)
        token_line_counts: Counter[str] = Counter()
        line_tokens: list[list[str]] = []
        for _, txt, _ in items:
            toks = list(dict.fromkeys(w for w in _WORD_TOKEN_RE.findall(txt) if len(w) >= 4))
            line_tokens.append(toks)
            for w in toks:
                token_line_counts[w.lower()] += 1

        sub_choices: list[tuple[str, str, tuple[float, float, float, float], str]] = []

        # 1. Unique-token grounded lookup
        unique_tok_cands = []
        for (_, txt, bb), toks in zip(items, line_tokens):
            uniq = [w for w in toks if token_line_counts[w.lower()] == 1 and w != txt]
            if uniq and len(txt) >= 5:
                tok = rng.choice(uniq)
                q_tok = pick_prompt(VQA_GROUNDED_LINE_LOOKUP_QUESTIONS, rng, split=split, cue=tok)
                unique_tok_cands.append((q_tok, txt, bb, "text"))
        if unique_tok_cands:
            sub_choices.append(rng.choice(unique_tok_cands))
            sub_choices.append(rng.choice(unique_tok_cands))

        # 2. Region-anchored grounded OCR (asymmetric random padding)
        region_cands = []
        for _, txt, bb in items:
            x0, y0, x1, y1 = bb
            chosen_box = None
            for _ in range(4):
                pl = rng.randint(12, 85)
                pt = rng.randint(10, 65)
                pr = rng.randint(12, 85)
                pb = rng.randint(10, 65)
                cx0 = max(0, int(round(x0 * 10)) - pl)
                cy0 = max(0, int(round(y0 * 10)) - pt)
                cx1 = min(1000, int(round(x1 * 10)) + pr)
                cy1 = min(1000, int(round(y1 * 10)) + pb)
                cx0_f, cy0_f, cx1_f, cy1_f = cx0 / 10.0, cy0 / 10.0, cx1 / 10.0, cy1 / 10.0
                others = sum(
                    1 for _, _, ob in items
                    if ob is not bb and cx0_f <= (ob[0] + ob[2]) / 2.0 <= cx1_f and cy0_f <= (ob[1] + ob[3]) / 2.0 <= cy1_f
                )
                if others == 0:
                    chosen_box = (cx0, cy0, cx1, cy1)
                    break
            if chosen_box is not None:
                cx0, cy0, cx1, cy1 = chosen_box
                q_reg = pick_prompt(
                    VQA_GROUNDED_REGION_QUESTIONS, rng, split=split, box=f"[{cx0}, {cy0}, {cx1}, {cy1}]"
                )
                region_cands.append((q_reg, txt, bb, "text"))
        if region_cands:
            sub_choices.append(rng.choice(region_cands))
            sub_choices.append(rng.choice(region_cands))

        # 3. Unambiguous color attribute with provenance
        for obj, txt, bb in items:
            cols = obj.colors or []
            if cols and text_counts[txt] == 1 and (bb[3] - bb[1]) >= 2.0:
                q_col = pick_prompt(VQA_COLOR_PROMPTS, rng, split=split, txt=txt)
                sub_choices.append((q_col, cols[0], bb, "color"))
                break

        # 4. Strict document-only reading-order first line
        if sample.code.startswith("A") and len(sample.annotation.objects) <= 3:
            _, first_t, first_bb = items[0]
            if len(first_t) >= 5 and not first_t.replace(".", "").isdigit() and (first_bb[3] - first_bb[1]) >= 1.5:
                q_first = pick_prompt(VQA_GROUNDED_FIRST_QUESTIONS, rng, split=split)
                sub_choices.append((q_first, first_t, first_bb, "text"))

        if not sub_choices:
            _, txt, bb = max(items, key=lambda x: (x[2][2] - x[2][0]) * (x[2][3] - x[2][1]))
            cx0 = max(0, int(round(bb[0] * 10)) - rng.randint(10, 60))
            cy0 = max(0, int(round(bb[1] * 10)) - rng.randint(10, 50))
            cx1 = min(1000, int(round(bb[2] * 10)) + rng.randint(10, 60))
            cy1 = min(1000, int(round(bb[3] * 10)) + rng.randint(10, 50))
            q_reg = pick_prompt(
                VQA_GROUNDED_REGION_QUESTIONS, rng, split=split, box=f"[{cx0}, {cy0}, {cx1}, {cy1}]"
            )
            sub_choices.append((q_reg, txt, bb, "text"))

        question, ans, ev_bb, ans_kind = rng.choice(sub_choices)
        ev_1000 = [int(round(v * 10)) for v in ev_bb]
        target_vqa: dict[str, Any] = {
            "kind": "grounded",
            "answer_kind": ans_kind,
            "answer": ans,
            "evidence_box_norm100": list(ev_bb),
            "evidence_box_norm1000": ev_1000,
        }
        if ans_kind == "color":
            target_vqa["family"] = _color_family(ans)

        return TaskSpec(
            task_id=tid, sample_id=sample.sample_id, code=sample.code,
            image_path=str(sample.image_path), image_size=img_size,
            task_type="vqa_grounded", output_format="vqa_json",
            prompt=pick_prompt(VQA_GROUNDED_PROMPTS, rng, split=split, question=question),
            image_complexity=sample.complexity.score, task_complexity=tc,
            target_vqa=target_vqa,
            target_text=json.dumps({"answer": ans, "evidence_box": ev_1000}, ensure_ascii=False),
            metadata={"evidence_box_norm100": list(ev_bb)},
        )

    def _make_vqa_numeric_reasoning(
        self, tid: str, sample: OCRSample, img_size, tc: float, rng: random.Random, split: PromptSplit = "train"
    ) -> TaskSpec:
        """Deterministic arithmetic/comparison OCR VQA; falls back cleanly if no reliable numerics exist."""
        cands = extract_numeric_reasoning_candidates(sample.annotation)
        if not cands:
            return self._make_vqa_count(tid, sample, img_size, tc, rng, split)

        cand = rng.choice(cands)
        vals: list[float] = cand["values"]
        label: str = cand["label"]
        ops = ["diff", "max", "min", "count_above"]
        if cand["allow_sum"]:
            ops.append("sum")
        op = rng.choice(ops)

        if op == "sum":
            ans_val = sum(vals)
            prompt = pick_prompt(NUMERIC_SUM_PROMPTS, rng, split=split, label=label, items_hint=cand["items_hint"])
        elif op == "diff":
            ans_val = max(vals) - min(vals)
            prompt = pick_prompt(NUMERIC_DIFF_PROMPTS, rng, split=split, label=label)
        elif op == "max":
            ans_val = max(vals)
            prompt = pick_prompt(NUMERIC_MAX_PROMPTS, rng, split=split, label=label)
        elif op == "min":
            ans_val = min(vals)
            prompt = pick_prompt(NUMERIC_MIN_PROMPTS, rng, split=split, label=label)
        else:
            svals = sorted(set(vals))
            mid = 0.5 * (svals[0] + svals[-1])
            thresh = round(mid, 1) if abs(mid - round(mid)) > 0.1 else int(round(mid))
            ans_val = float(sum(1 for v in vals if v > thresh))
            prompt = pick_prompt(NUMERIC_COUNT_ABOVE_PROMPTS, rng, split=split, label=label, thresh=thresh)

        num_meta: dict[str, Any] = {"numeric_kind": cand["kind"], "values": vals}
        if cand.get("evidence_boxes"):
            num_meta["evidence_boxes_norm100"] = [list(b) for b in cand["evidence_boxes"]]

        return TaskSpec(
            task_id=tid, sample_id=sample.sample_id, code=sample.code,
            image_path=str(sample.image_path), image_size=img_size,
            task_type="vqa_numeric_reasoning", output_format="vqa_short",
            prompt=prompt,
            image_complexity=sample.complexity.score, task_complexity=tc,
            target_vqa={
                "kind": "float",
                "answer": _fmt_num(ans_val),
                "answer_float": round(ans_val, 4),
                "tol": 0.01 if op != "count_above" else 0.0,
                "op": op,
            },
            metadata=num_meta,
        )

    def _make_vqa_rule_logic(
        self, tid: str, sample: OCRSample, img_size, tc: float, rng: random.Random, split: PromptSplit = "train"
    ) -> TaskSpec:
        """Deterministic conditional rule/sign logic VQA; falls back cleanly if no unambiguous rule exists."""
        rules = extract_reliable_rules(sample.annotation)
        if not rules:
            return self._make_vqa_presence(tid, sample, img_size, tc, rng, split)

        rule = rng.choice(rules)
        rkind = rule["kind"]
        if rkind == "time_range":
            s, e = int(rule["start_min"]), int(rule["end_min"])
            ask_inside = rng.random() < 0.5
            if ask_inside:
                q_min = rng.randint(s + 30, e - 30)
                ans = "yes"
            else:
                outside_choices = []
                if s >= 90:
                    outside_choices.append(s - 60)
                if e <= 22 * 60 + 30:
                    outside_choices.append(e + 60)
                q_min = rng.choice(outside_choices) if outside_choices else (e + 90) % (24 * 60)
                ans = "no"
            prompt = pick_prompt(RULE_TIME_PROMPTS, rng, split=split, query_time=_fmt_time_24(q_min))
        elif rkind == "limit":
            lim = float(rule["limit_val"])
            polarity = rule["polarity"]
            ask_ok = rng.random() < 0.5
            if polarity == "max":
                q_val = round(lim * (0.70 if ask_ok else 1.35), 1)
            else:
                q_val = round(lim * (1.30 if ask_ok else 0.70), 1)
            if abs(q_val - round(q_val)) < 1e-6:
                q_val_str = str(int(round(q_val)))
            else:
                q_val_str = f"{q_val:.1f}"
            ans = "yes" if ask_ok else "no"
            prompt = pick_prompt(RULE_LIMIT_PROMPTS, rng, split=split, query_val=q_val_str, unit=rule["unit"])
        else:
            present_actions = {r["action"] for r in rules if r["kind"] == "prohibition"}
            absent_actions = [act for _, act, _ in _PROHIBITION_PATTERNS if act not in present_actions]
            if absent_actions and rng.random() < 0.5:
                q_action = rng.choice(absent_actions)
                ans = "no"
            else:
                q_action = rule["action"]
                ans = "yes"
            prompt = pick_prompt(RULE_PROHIBITION_PROMPTS, rng, split=split, action=q_action)

        meta: dict[str, Any] = {"rule_kind": rkind, "raw_rule": rule["raw"]}
        if rule.get("evidence_box"):
            meta["evidence_box_norm100"] = list(rule["evidence_box"])

        return TaskSpec(
            task_id=tid, sample_id=sample.sample_id, code=sample.code,
            image_path=str(sample.image_path), image_size=img_size,
            task_type="vqa_rule_logic", output_format="vqa_short",
            prompt=prompt,
            image_complexity=sample.complexity.score, task_complexity=tc,
            target_vqa={"kind": "yes_no", "answer": ans},
            metadata=meta,
        )

    def _make_vqa_unanswerable(
        self, tid: str, sample: OCRSample, img_size, tc: float, rng: random.Random, split: PromptSplit = "train"
    ) -> TaskSpec:
        """Balanced abstention VQA (~50% answerable, ~50% unanswerable) sharing identical question templates."""
        question, is_answerable, ans_txt = build_balanced_abstention_qa(
            sample.annotation,
            rng,
            negative_pool=self.negative_pool,
            sample=sample,
            prompt_split=split,
        )
        use_json = tc >= 0.45 and rng.random() < 0.5

        if is_answerable and ans_txt is not None:
            ev_boxes = [
                list(bb)
                for _, _, ln in sample.annotation.all_lines()
                if ans_txt.lower() in (ln.text or "").lower()
                for bb in (polygon_to_bbox(ln.polygon),)
                if bb is not None
            ]
            ans_meta: dict[str, Any] = {"evidence_boxes_norm100": ev_boxes} if ev_boxes else {}
            if use_json:
                return TaskSpec(
                    task_id=tid, sample_id=sample.sample_id, code=sample.code,
                    image_path=str(sample.image_path), image_size=img_size,
                    task_type="vqa_unanswerable", output_format="vqa_json",
                    prompt=pick_prompt(VQA_UNANSWERABLE_JSON_PROMPTS, rng, split=split, question=question),
                    image_complexity=sample.complexity.score, task_complexity=tc,
                    target_vqa={"kind": "unanswerable_json", "answerable": True, "answer": ans_txt},
                    target_text=json.dumps({"answerable": True, "answer": ans_txt}, ensure_ascii=False),
                    metadata=ans_meta,
                )
            return TaskSpec(
                task_id=tid, sample_id=sample.sample_id, code=sample.code,
                image_path=str(sample.image_path), image_size=img_size,
                task_type="vqa_unanswerable", output_format="vqa_short",
                prompt=pick_prompt(VQA_UNANSWERABLE_PROMPTS, rng, split=split, question=question),
                image_complexity=sample.complexity.score, task_complexity=tc,
                target_vqa={"kind": "text", "answer": ans_txt},
                metadata=ans_meta,
            )

        if use_json:
            return TaskSpec(
                task_id=tid, sample_id=sample.sample_id, code=sample.code,
                image_path=str(sample.image_path), image_size=img_size,
                task_type="vqa_unanswerable", output_format="vqa_json",
                prompt=pick_prompt(VQA_UNANSWERABLE_JSON_PROMPTS, rng, split=split, question=question),
                image_complexity=sample.complexity.score, task_complexity=tc,
                target_vqa={"kind": "unanswerable_json", "answerable": False, "answer": None},
                target_text=json.dumps({"answerable": False, "answer": None}),
            )
        return TaskSpec(
            task_id=tid, sample_id=sample.sample_id, code=sample.code,
            image_path=str(sample.image_path), image_size=img_size,
            task_type="vqa_unanswerable", output_format="vqa_short",
            prompt=pick_prompt(VQA_UNANSWERABLE_PROMPTS, rng, split=split, question=question),
            image_complexity=sample.complexity.score, task_complexity=tc,
            target_vqa={"kind": "unanswerable", "answer": "UNANSWERABLE"},
        )

    def _make_unit_test_ocr(
        self,
        tid: str,
        sample: OCRSample,
        img_size,
        tc: float,
        rng: random.Random,
        forced_fmt: OutputFormat | None,
        split: PromptSplit = "train",
    ) -> TaskSpec:
        """olmOCR-2 style presence, absence, and reading-order unit tests."""
        fmt: OutputFormat = forced_fmt or ("markdown" if tc >= 0.50 else "plain_text")
        tests = build_unit_tests(sample.annotation, rng)
        prompt = f"{pick_prompt(UNIT_TEST_OCR_PROMPTS, rng, split=split)}\n{_format_instruction(fmt, img_size, None, rng, split)}"
        return TaskSpec(
            task_id=tid, sample_id=sample.sample_id, code=sample.code,
            image_path=str(sample.image_path), image_size=img_size,
            task_type="unit_test_ocr", output_format=fmt,
            prompt=prompt,
            image_complexity=sample.complexity.score, task_complexity=tc,
            target_annotation=sample.annotation,
            target_text=render_target(sample.annotation, fmt, img_size),
            metadata={"unit_tests": tests},
        )

    def _make_table_cell_relation(
        self, tid: str, sample: OCRSample, img_size, tc: float, rng: random.Random, split: PromptSplit = "train"
    ) -> TaskSpec:
        """Table cell-relation lookup, adjacency, or structured JSON relation extraction."""
        tbl = extract_table_grid(sample.annotation)
        if not tbl:
            return self._make_vqa_spatial(tid, sample, img_size, tc, rng, split)

        relations = tbl["relations"]
        adjacencies = tbl["adjacencies"]

        if tc >= 0.65 and relations and rng.random() < 0.5:
            clean_rels = [{"row": r["row"], "col": r["col"], "value": r["value"]} for r in relations]
            rel_meta: dict[str, Any] = {"table_mode": "relations_json"}
            if "boxes" in tbl:
                rel_meta["evidence_boxes_norm100"] = [list(bb) for row in tbl["boxes"] for bb in row]
            return TaskSpec(
                task_id=tid, sample_id=sample.sample_id, code=sample.code,
                image_path=str(sample.image_path), image_size=img_size,
                task_type="table_cell_relation", output_format="vqa_json",
                prompt=pick_prompt(TABLE_RELATIONS_JSON_PROMPTS, rng, split=split),
                image_complexity=sample.complexity.score, task_complexity=tc,
                target_vqa={"kind": "table_relations", "relations": clean_rels},
                target_text=json.dumps({"relations": clean_rels}, ensure_ascii=False),
                metadata=rel_meta,
            )

        if relations and rng.random() < 0.65:
            rel = rng.choice(relations)
            prompt = pick_prompt(TABLE_LOOKUP_PROMPTS, rng, split=split, row=rel["row"], col=rel["col"])
            ans = rel["value"]
            meta: dict[str, Any] = {"table_mode": "lookup"}
            if "boxes" in tbl:
                meta["evidence_box_norm100"] = list(tbl["boxes"][int(rel["r_idx"])][int(rel["c_idx"])])
        elif adjacencies:
            adj = rng.choice(adjacencies)
            tpls = TABLE_ADJACENT_RIGHT_PROMPTS if adj["dir"] == "right" else TABLE_ADJACENT_BELOW_PROMPTS
            prompt = pick_prompt(tpls, rng, split=split, cell=adj["anchor"])
            ans = adj["target"]
            meta = {"table_mode": f"adjacent_{adj['dir']}"}
            if "boxes" in tbl:
                meta["evidence_box_norm100"] = list(tbl["boxes"][adj["r"]][adj["c"]])
        else:
            return self._make_vqa_spatial(tid, sample, img_size, tc, rng, split)

        return TaskSpec(
            task_id=tid, sample_id=sample.sample_id, code=sample.code,
            image_path=str(sample.image_path), image_size=img_size,
            task_type="table_cell_relation", output_format="vqa_short",
            prompt=prompt,
            image_complexity=sample.complexity.score, task_complexity=tc,
            target_vqa={"kind": "text", "answer": ans},
            metadata=meta,
        )

    def _make_ocr_verify_correct(
        self, tid: str, sample: OCRSample, img_size, tc: float, rng: random.Random, split: PromptSplit = "train"
    ) -> TaskSpec:
        """OCR verification & minimal-diff correction task."""
        raw_items = [
            (ln.text.strip(), polygon_to_bbox(ln.polygon))
            for _, _, ln in sample.annotation.all_lines()
            if ln.text.strip()
        ]
        if not raw_items:
            return self._make_full_ocr(tid, sample, img_size, tc, rng, "plain_text", split=split)
        total_raw = len(raw_items)
        full_page_lower = "\n".join(t for t, _ in raw_items).lower()
        # Cap draft length so verify/correct stays focused and avoids 4,000+ char single-typo cliffs
        max_lines = 25
        max_chars = 1500
        if len(raw_items) > max_lines:
            start = rng.randint(0, len(raw_items) - max_lines)
            raw_items = raw_items[start : start + max_lines]
        capped_items: list[tuple[str, tuple[float, float, float, float] | None]] = []
        tot_chars = 0
        for txt, bb in raw_items:
            if capped_items and tot_chars + len(txt) + 1 > max_chars:
                break
            capped_items.append((txt, bb))
            tot_chars += len(txt) + 1
        lines = [txt for txt, _ in capped_items]
        slice_boxes = [list(bb) for _, bb in capped_items if bb is not None]
        is_excerpt = len(lines) < total_raw
        clean_text = "\n".join(lines)
        is_exact = rng.random() < 0.30
        if is_exact:
            draft = clean_text
            edits: list[str] = []
            status = "exact"
        else:
            n_edits = 1 if tc < 0.60 else rng.randint(1, 3)
            extra_toks: list[str] = []
            if self.negative_pool is not None:
                for _ in range(4):
                    nt = self.negative_pool.sample_negative_token(
                        sample, rng, forbid_text_lower=full_page_lower
                    )
                    if nt and nt not in extra_toks:
                        extra_toks.append(nt)
            draft, edits = corrupt_transcript(
                lines, rng, n_edits=n_edits, extra_tokens=extra_toks or None
            )
            status = "corrected"

        prompt = pick_prompt(OCR_VERIFY_CORRECT_PROMPTS, rng, split=split, draft=draft)
        if is_excerpt:
            scope_note = (
                f'\nNote: The draft below covers ONLY a contiguous {len(lines)}-line excerpt of the image '
                f'(from "{lines[0][:40]}" to "{lines[-1][:40]}"). Verify and return ONLY this excerpt—do NOT '
                f"add lines from outside this excerpt."
            )
            if "\n\nDRAFT:\n" in prompt:
                prompt = prompt.replace("\n\nDRAFT:\n", f"{scope_note}\n\nDRAFT:\n", 1)
            else:
                prompt = f"{scope_note.lstrip()}\n{prompt}"

        vc_meta: dict[str, Any] = {"edits": edits, "is_exact": is_exact, "is_excerpt": is_excerpt}
        if slice_boxes:
            vc_meta["evidence_boxes_norm100"] = slice_boxes

        return TaskSpec(
            task_id=tid, sample_id=sample.sample_id, code=sample.code,
            image_path=str(sample.image_path), image_size=img_size,
            task_type="ocr_verify_correct", output_format="vqa_json",
            prompt=prompt,
            image_complexity=sample.complexity.score, task_complexity=tc,
            target_vqa={
                "kind": "verify_correct",
                "status": status,
                "draft_text": draft,
                "clean_text": clean_text,
                "edits": edits,
            },
            target_text=json.dumps({"status": status, "corrected_text": clean_text}, ensure_ascii=False),
            metadata=vc_meta,
        )

    def _make_orientation_trap(
        self,
        tid: str,
        sample: OCRSample,
        img_size,
        tc: float,
        rng: random.Random,
        forced_fmt: OutputFormat | None,
        split: PromptSplit = "train",
    ) -> TaskSpec:
        """Rotated (90/180/270), horizontally mirrored, or upright-control orientation trap with exact transformed polygons."""
        if forced_fmt is None and rng.random() < 0.55:
            choice = rng.choice(["normal", *VALID_TRANSFORMS])
            if choice == "normal":
                tr_opt: ImageTransform | None = None
                tr_ann = sample.annotation
                tr_size = img_size
            else:
                tr_opt = choice  # type: ignore[assignment]
                tr_ann = transform_annotation(sample.annotation, tr_opt)
                tr_size = transform_image_size(img_size, tr_opt)
            clean_txt = render_target(tr_ann, "plain_text", tr_size)
            return TaskSpec(
                task_id=tid, sample_id=sample.sample_id, code=sample.code,
                image_path=str(sample.image_path), image_size=tr_size,
                task_type="orientation_trap", output_format="vqa_json",
                prompt=pick_prompt(ORIENTATION_TRAP_DIAGNOSE_PROMPTS, rng, split=split),
                image_complexity=min(1.0, sample.complexity.score + (0.15 if tr_opt else 0.0)), task_complexity=tc,
                target_annotation=tr_ann,
                target_vqa={"kind": "orientation_diagnose", "orientation": choice, "text": clean_txt},
                target_text=json.dumps({"orientation": choice, "text": clean_txt}, ensure_ascii=False),
                image_transform=tr_opt,
                metadata={"image_transform": tr_opt},
            )

        tr: ImageTransform = rng.choice(VALID_TRANSFORMS)
        tr_ann = transform_annotation(sample.annotation, tr)
        tr_size = transform_image_size(img_size, tr)
        fmt: OutputFormat = forced_fmt or ("json_canonical" if tc >= 0.80 else "plain_text")
        prompt = f"{pick_prompt(ORIENTATION_TRAP_OCR_PROMPTS, rng, split=split)}\n{_format_instruction(fmt, tr_size, None, rng, split)}"
        return TaskSpec(
            task_id=tid, sample_id=sample.sample_id, code=sample.code,
            image_path=str(sample.image_path), image_size=tr_size,
            task_type="orientation_trap", output_format=fmt,
            prompt=prompt,
            image_complexity=min(1.0, sample.complexity.score + 0.15), task_complexity=tc,
            target_annotation=tr_ann,
            target_text=render_target(tr_ann, fmt, tr_size),
            image_transform=tr,
            metadata={"image_transform": tr},
        )

    def _make_strict_schema_ocr(
        self, tid: str, sample: OCRSample, img_size, tc: float, rng: random.Random, split: PromptSplit = "train"
    ) -> TaskSpec:
        """Strict JSON-Schema conformance task (enforcing additionalProperties: false, bounds, enums, regexes)."""
        dspec = sample_dynamic_schema(rng, max(tc, 0.60))
        schema = dspec.to_json_schema(img_size)
        schema_str = json.dumps(schema, indent=2)
        prompt = pick_prompt(STRICT_SCHEMA_PROMPTS, rng, split=split, schema_json=schema_str)
        if dspec.box_key:
            if dspec.coord_scale == "pixel" and img_size:
                w, h = int(img_size[0]), int(img_size[1])
                prompt = f"{prompt}\nImage dimensions: {w}x{h} pixels (x in 0..{w}, y in 0..{h})."
            elif dspec.coord_scale == "norm100":
                prompt = f"{prompt}\nCoordinate scale: 0.0–100.0 percentages (NOT 0–1000)."
        return TaskSpec(
            task_id=tid, sample_id=sample.sample_id, code=sample.code,
            image_path=str(sample.image_path), image_size=img_size,
            task_type="strict_schema_ocr", output_format="json_schema_strict",
            prompt=prompt,
            image_complexity=sample.complexity.score, task_complexity=tc,
            target_annotation=sample.annotation,
            target_text=render_target(sample.annotation, "json_schema_strict", img_size, dspec),
            dynamic_spec=dspec,
            json_schema=schema,
        )

    # ---- Existing OCR tasks (upgraded with prompt variety & real cross-image negatives) ----

    def _make_spot_text(
        self, tid: str, sample: OCRSample, img_size, tc: float, rng: random.Random, split: PromptSplit = "train"
    ) -> TaskSpec:
        from .schema import Point

        lines = [(ln.text.strip(), ln.polygon) for _, _, ln in sample.annotation.all_lines() if ln.text.strip() and ln.polygon]
        # Build multi-line object/phrase candidates (2-4 lines) so models learn multi-line sign/phrase grounding too
        multiline_cands: list[tuple[str, list[Point]]] = []
        for obj in sample.annotation.objects:
            obj_lns = [ln for ln in obj.lines if (ln.text or "").strip() and ln.polygon]
            if 2 <= len(obj_lns) <= 4:
                phrase = " ".join(ln.text.strip() for ln in obj_lns)
                pts = [pt for ln in obj_lns for pt in (ln.polygon or [])]
                bb = polygon_to_bbox(pts)
                if bb and 6 <= len(phrase) <= 90:
                    poly = [
                        Point(x=bb[0], y=bb[1]),
                        Point(x=bb[2], y=bb[1]),
                        Point(x=bb[2], y=bb[3]),
                        Point(x=bb[0], y=bb[3]),
                    ]
                    multiline_cands.append((phrase, poly))

        negative = (tc >= 0.65 and rng.random() < 0.20) or not lines
        is_multiline = (not negative) and bool(multiline_cands) and (rng.random() < 0.35)
        use_poly = (tc >= 0.65) and (not is_multiline)
        coord_scale: Literal["norm1000", "pixel"] = rng.choice(["norm1000", "pixel"]) if (img_size and tc >= 0.65) else "norm1000"

        if negative:
            raw_texts = [t for t, _ in lines]
            full_low = "\n".join(raw_texts).lower()
            ref_len = len(rng.choice(raw_texts)) if raw_texts else None
            target_str = (
                self.negative_pool.sample_negative_line(
                    sample, rng, prefer_len=ref_len, forbid_text_lower=full_low
                )
                if self.negative_pool is not None
                else None
            ) or _clean_fallback_negative_line(raw_texts, full_low, rng)
            target_ann = OCRAnnotation(objects=[], no_text=True)
        elif is_multiline:
            target_str, target_poly = rng.choice(multiline_cands)
            target_ann = OCRAnnotation(objects=[Text(lines=[TextLine(text=target_str, polygon=target_poly)])])
        else:
            target_str, _ = rng.choice(lines)
            t_low = target_str.strip().lower()
            matched_lns = [TextLine(text=t, polygon=p) for t, p in lines if t.strip().lower() == t_low]
            target_ann = OCRAnnotation(objects=[Text(lines=matched_lns)])
        dspec = DynamicSchemaSpec(
            root_key="matches",
            text_key="text",
            box_key="polygon" if use_poly else "bbox",
            box_kind="polygon" if use_poly else "bbox",
            coord_scale=coord_scale,
        )
        prompt = f"{pick_prompt(SPOT_TEXT_PROMPTS, rng, split=split, q=target_str)}\n{dspec.prompt_description(img_size, rng=rng, split=split)}"
        return TaskSpec(
            task_id=tid, sample_id=sample.sample_id, code=sample.code,
            image_path=str(sample.image_path), image_size=img_size,
            task_type="spot_text", output_format="json_dynamic",
            prompt=prompt,
            image_complexity=sample.complexity.score, task_complexity=tc,
            target_annotation=target_ann,
            target_text=render_target(target_ann, "json_dynamic", img_size, dspec),
            dynamic_spec=dspec,
            metadata={"query_text": target_str, "is_negative": negative, "is_multiline_phrase": is_multiline},
        )

    def _make_region_ocr(
        self,
        tid: str,
        sample: OCRSample,
        img_size,
        tc: float,
        rng: random.Random,
        forced_fmt: OutputFormat | None,
        split: PromptSplit = "train",
    ) -> TaskSpec:
        objs = [
            o for o in sample.annotation.objects
            if any(ln.polygon and (ln.text or "").strip() and not ln.illegible for ln in o.lines)
        ]
        if not objs:
            return self._make_full_ocr(tid, sample, img_size, tc, rng, forced_fmt, split=split)
        chosen = rng.choice(objs)
        pts = [pt for ln in chosen.lines for pt in (ln.polygon or [])]
        bb = polygon_to_bbox(pts)
        assert bb is not None
        region = (max(0.0, bb[0] - 3.0), max(0.0, bb[1] - 3.0), min(100.0, bb[2] + 3.0), min(100.0, bb[3] + 3.0))
        sub_ann = _sub_annotation_in_box(sample.annotation, region)
        if not sub_ann.all_lines():
            return self._make_full_ocr(tid, sample, img_size, tc, rng, forced_fmt, split=split)
        fmt: OutputFormat = forced_fmt or ("json_lines" if tc >= 0.6 else "plain_text")
        r1000 = [int(round(v * 10)) for v in region]
        prompt = f"{pick_prompt(REGION_OCR_PROMPTS, rng, split=split, box=r1000)}\n{_format_instruction(fmt, img_size, None, rng, split)}"
        return TaskSpec(
            task_id=tid, sample_id=sample.sample_id, code=sample.code,
            image_path=str(sample.image_path), image_size=img_size,
            task_type="region_ocr", output_format=fmt,
            prompt=prompt,
            image_complexity=sample.complexity.score, task_complexity=tc,
            target_annotation=sub_ann,
            target_text=render_target(sub_ann, fmt, img_size),
            metadata={"region_norm100": list(region)},
        )

    def _make_filtered_ocr(
        self,
        tid: str,
        sample: OCRSample,
        img_size,
        tc: float,
        rng: random.Random,
        forced_fmt: OutputFormat | None,
        split: PromptSplit = "train",
    ) -> TaskSpec:
        types = sorted({o.type for o in sample.annotation.objects if o.type})
        scripts = sorted({o.script for o in sample.annotation.objects if o.script})
        if len(types) >= 2:
            t_val = rng.choice(types)
            sub_objs = [o for o in sample.annotation.objects if o.type == t_val]
            pred_desc = f'text blocks of type "{t_val}"'
        elif len(scripts) >= 2:
            s_val = rng.choice(scripts)
            sub_objs = [o for o in sample.annotation.objects if o.script == s_val]
            pred_desc = f'text written in ISO-15924 script "{s_val}"'
        else:
            return self._make_region_ocr(tid, sample, img_size, tc, rng, forced_fmt, split)

        sub_ann = OCRAnnotation(objects=sub_objs, no_text=(len(sub_objs) == 0))
        fmt: OutputFormat = forced_fmt or ("json_blocks" if tc >= 0.65 else "json_lines")
        prompt = f"{pick_prompt(FILTERED_OCR_PROMPTS, rng, split=split, pred=pred_desc)}\n{_format_instruction(fmt, img_size, None, rng, split)}"
        return TaskSpec(
            task_id=tid, sample_id=sample.sample_id, code=sample.code,
            image_path=str(sample.image_path), image_size=img_size,
            task_type="filtered_ocr", output_format=fmt,
            prompt=prompt,
            image_complexity=sample.complexity.score, task_complexity=tc,
            target_annotation=sub_ann,
            target_text=render_target(sub_ann, fmt, img_size),
            metadata={"filter": pred_desc},
        )

    def _make_full_ocr(
        self,
        tid: str,
        sample: OCRSample,
        img_size,
        tc: float,
        rng: random.Random,
        forced_fmt: OutputFormat | None,
        single_turn: bool = False,
        split: PromptSplit = "train",
    ) -> TaskSpec:
        if forced_fmt:
            fmt = forced_fmt
        elif single_turn:
            fmt = rng.choice(["markdown", "markdown", "plain_text", "xml_tagged", "json_blocks"])
        elif tc < 0.35:
            fmt = rng.choice(["plain_text", "json_lines"])
        elif tc < 0.60:
            fmt = rng.choice(["markdown", "xml_tagged", "plain_text"])
        else:
            fmt = rng.choice(["markdown", "json_pixels", "json_blocks", "json_dynamic"])
        dspec = sample_dynamic_schema(rng, tc) if fmt in ("json_dynamic", "json_schema_strict") else None
        prompt = f"{pick_prompt(FULL_OCR_PROMPTS, rng, split=split)}\n{_format_instruction(fmt, img_size, dspec, rng, split)}"
        return TaskSpec(
            task_id=tid, sample_id=sample.sample_id, code=sample.code,
            image_path=str(sample.image_path), image_size=img_size,
            task_type="full_ocr", output_format=fmt,
            prompt=prompt,
            image_complexity=sample.complexity.score, task_complexity=tc,
            target_annotation=sample.annotation,
            target_text=render_target(sample.annotation, fmt, img_size, dspec),
            dynamic_spec=dspec,
            json_schema=dspec.to_json_schema(img_size) if (fmt == "json_schema_strict" and dspec) else None,
        )

    def _make_grounded_ocr(
        self,
        tid: str,
        sample: OCRSample,
        img_size,
        tc: float,
        rng: random.Random,
        forced_fmt: OutputFormat | None,
        split: PromptSplit = "train",
    ) -> TaskSpec:
        if forced_fmt:
            fmt = forced_fmt
        elif tc >= 0.80:
            fmt = rng.choice(["json_canonical", "json_pixels"])
        else:
            fmt = rng.choice(["json_pixels", "json_dynamic", "json_blocks", "json_canonical"])
        dspec = sample_dynamic_schema(rng, max(tc, 0.65)) if fmt in ("json_dynamic", "json_schema_strict") else None
        prompt = f"{pick_prompt(GROUNDED_OCR_PROMPTS, rng, split=split)}\n{_format_instruction(fmt, img_size, dspec, rng, split)}"
        return TaskSpec(
            task_id=tid, sample_id=sample.sample_id, code=sample.code,
            image_path=str(sample.image_path), image_size=img_size,
            task_type="grounded_ocr", output_format=fmt,
            prompt=prompt,
            image_complexity=sample.complexity.score, task_complexity=tc,
            target_annotation=sample.annotation,
            target_text=render_target(sample.annotation, fmt, img_size, dspec),
            dynamic_spec=dspec,
            json_schema=dspec.to_json_schema(img_size) if (fmt == "json_schema_strict" and dspec) else None,
        )
