"""Regression tests from the December 2026 review of veriread (commit 90088c3).

Each test states the behaviour the environment should have. All 19 fail on
commit 90088c3. Put the file in tests/ and fix until green.
"""
from __future__ import annotations

import asyncio
import json
import random
import re
from pathlib import Path

import pytest
from PIL import Image

from veriread import OCRAnnotation, OCRDataset, MultiTurnOCREnv, Point, RewardEngine, TaskGenerator, Text, TextLine
from veriread.adapters.tinker_adapter import OCRMessageEnv
from veriread.dataset import OCRSample
from veriread.difficulty import score_image_complexity
from veriread.rewards import _text_sim
from veriread.tasks import _NEGATIVE_DECOYS
from veriread.tools import ToolCall, VisualToolExecutor, parse_tool_calls
from veriread.verifiers import extract_numeric_reasoning_candidates

EN = dict(language="en", script="Latn")
GEN, ENG = TaskGenerator(), RewardEngine()


def box(x0, y0, x1, y1):
    return [Point(x=x0, y=y0), Point(x=x1, y=y0), Point(x=x1, y=y1), Point(x=x0, y=y1)]


def sample(tmp_path: Path, objs: list[Text], size=(1240, 1650), code="A1") -> OCRSample:
    path = tmp_path / f"{code}_{len(objs)}_{size[0]}.png"
    Image.new("RGB", size, (255, 255, 255)).save(path)
    ann = OCRAnnotation(objects=objs)
    meta = {"id": path.stem, "code": code, "width": size[0], "height": size[1]}
    return OCRSample(f"{code}__{path.stem}", code, path, ann, meta, score_image_complexity(ann, code=code, meta=meta))


def gold(spec) -> str:
    return spec.target_text if spec.target_text is not None else str(spec.target_vqa["answer"])


def body_page(n_lines: int = 30, pitch: float = 3.0) -> list[Text]:
    return [
        Text(type="paragraph", **EN, lines=[TextLine(text=f"Line {i} of ordinary body text number {i * 37}", polygon=box(8, 4 + pitch * i, 92, 6 + pitch * i))])
        for i in range(n_lines)
    ]


# ---- text similarity -------------------------------------------------------

def test_page_similarity_stays_high_for_a_nearly_correct_long_page():
    rng = random.Random(0)
    licence = " ".join((Path(__file__).resolve().parents[1] / "LICENSE").read_text(encoding="utf-8").split())[:3000]
    chars = list(licence)
    for k in rng.sample(range(len(chars)), len(chars) * 3 // 100):  # 3% wrong characters
        chars[k] = rng.choice("abcdefghijklmnopqrstuvwxyz")
    assert _text_sim(licence, "".join(chars)) > 0.85


def test_short_answer_gold_ending_in_punctuation_scores_one(tmp_path):
    s = sample(tmp_path, [Text(type="paragraph", **EN, lines=[TextLine(text="Acme Inc.", polygon=box(10, 10, 40, 13)), TextLine(text="Est. 1987.", polygon=box(10, 15, 40, 18))])])
    spec = GEN.generate(s, 0.3, random.Random(0), forced_task_type="vqa_reading_order")
    assert ENG.score(spec, gold(spec)).total == pytest.approx(1.0)


# ---- the reference answer must score 1.0 -----------------------------------

@pytest.mark.parametrize("objs", [
    [Text(type="kv_pair", **EN, lines=[TextLine(text="Invoice No", polygon=box(10, 30, 30, 32)), TextLine(text="99421-A", polygon=box(35, 30, 50, 32))])],
    [Text(type="heading", **EN, lines=[TextLine(text="Annual Report", polygon=box(10, 5, 60, 8)), TextLine(text="Fiscal Year 2024", polygon=box(10, 9, 60, 12))])],
    [Text(type="list_item", **EN, lines=[TextLine(text="apples and pears", polygon=box(10, 40, 40, 42)), TextLine(text="bread and butter", polygon=box(10, 43, 40, 45))])],
], ids=["kv_pair", "two_line_heading", "list"])
def test_reference_markdown_scores_one(tmp_path, objs):
    spec = GEN.generate(sample(tmp_path, objs), 0.5, random.Random(0), forced_task_type="full_ocr", forced_format="markdown")
    assert ENG.score(spec, spec.target_text).total == pytest.approx(1.0)


def test_reference_answer_with_dot_leaders_is_not_flagged_as_a_loop(tmp_path):
    toc = [Text(type="list_item", **EN, lines=[TextLine(text=f"{i}. Chapter {i} " + "." * 90 + f" {i * 7}", polygon=box(10, 10 + 3 * i, 90, 12 + 3 * i)) for i in range(1, 6)])]
    spec = GEN.generate(sample(tmp_path, toc), 0.3, random.Random(0), forced_task_type="full_ocr", forced_format="json_lines")
    rb = ENG.score(spec, spec.target_text)
    assert rb.length_penalty == 0.0 and rb.total == pytest.approx(1.0)


def test_grounded_reference_box_in_top_left_corner_scores_one(tmp_path):
    s = sample(tmp_path, [Text(type="heading", **EN, lines=[TextLine(text="Contents page", polygon=box(2, 2, 9, 5))])])
    spec = GEN.generate(s, 0.5, random.Random(0), forced_task_type="vqa_grounded")
    assert ENG.score(spec, spec.target_text).total == pytest.approx(1.0)


def test_spot_text_accepts_every_occurrence_of_the_query(tmp_path):
    s = sample(tmp_path, [Text(type="table_cell", **EN, lines=[TextLine(text="Total", polygon=box(10, 50, 20, 52))]), Text(type="table_cell", **EN, lines=[TextLine(text="Total", polygon=box(60, 50, 70, 52))])])
    both = json.dumps({"matches": [{"text": "Total", "bbox": [100, 500, 200, 520]}, {"text": "Total", "bbox": [600, 500, 700, 520]}]})
    spec = GEN.generate(s, 0.5, random.Random(0), forced_task_type="spot_text")
    assert ENG.score(spec, both).total > 0.95


# ---- answers must not be available without looking at the image -------------

def _mean_reward(s, task_type, policy, n=200):
    specs = [GEN.generate(s, [0.3, 0.5, 0.7, 0.9][i % 4], random.Random(i), forced_task_type=task_type) for i in range(n)]
    return sum(ENG.score(sp, policy(sp)).total for sp in specs) / n


def test_presence_cannot_be_solved_from_the_decoy_list(tmp_path):
    def blind(spec):
        return "no" if re.search(r'"(.+?)"', spec.prompt, re.S).group(1) in _NEGATIVE_DECOYS else "yes"
    assert _mean_reward(sample(tmp_path, body_page()), "vqa_presence", blind) < 0.75


def test_unanswerable_template_is_not_always_unanswerable(tmp_path):
    def always_abstain(spec):
        return "UNANSWERABLE" if spec.output_format == "vqa_short" else '{"answerable": false, "answer": null}'
    assert _mean_reward(sample(tmp_path, body_page()), "vqa_unanswerable", always_abstain) < 0.75


def test_region_question_does_not_give_away_the_evidence_box(tmp_path):
    s = sample(tmp_path, body_page(12, pitch=7.0))  # well-separated lines, so region questions are generated
    ious = []
    for i in range(300):
        spec = GEN.generate(s, 0.6, random.Random(i), forced_task_type="vqa_grounded")
        m = re.search(r"region \[(\d+), (\d+), (\d+), (\d+)\]", spec.prompt)
        if m:
            x0, y0, x1, y1 = map(int, m.groups())
            pred = json.dumps({"answer": "", "evidence_box": [x0 + 25, y0 + 20, x1 - 25, y1 - 20]})
            ious.append(ENG.score(spec, pred).details["evidence_iou"])
    assert ious and sum(ious) / len(ious) < 0.8


def test_empty_output_on_a_text_page_earns_only_the_format_floor(tmp_path):
    spec = GEN.generate(sample(tmp_path, body_page()), 0.9, random.Random(0), forced_task_type="grounded_ocr", forced_format="json_canonical")
    assert ENG.score(spec, '{"objects": []}').total <= 0.10


# ---- tools ------------------------------------------------------------------

def test_crop_zoom_keeps_aspect_ratio(tmp_path):
    s = sample(tmp_path, body_page(2), size=(2480, 3300))
    res = VisualToolExecutor(s.image_path).execute(ToolCall("crop_zoom", {"x0": 0, "y0": 300, "x1": 1000, "y1": 330, "scale": 2}), encode_data_url=False)
    assert res.image_size[0] / res.image_size[1] == pytest.approx(2480 / 99, rel=0.05)


def test_crop_zoom_reads_small_coordinates_on_the_1000_grid(tmp_path):
    s = sample(tmp_path, body_page(2), size=(2000, 2000))
    ex = VisualToolExecutor(s.image_path)
    ex.execute(ToolCall("crop_zoom", {"x0": 0, "y0": 0, "x1": 100, "y1": 100, "scale": 1}), encode_data_url=False)
    assert ex.history[-1].box_norm100 == pytest.approx((0.0, 0.0, 10.0, 10.0))


def test_tinker_env_crops_from_the_full_resolution_image(tmp_path):
    s = sample(tmp_path, body_page(2), size=(2480, 3300))
    spec = GEN.generate(s, 0.3, random.Random(0), forced_task_type="full_ocr", forced_format="json_lines")
    env = OCRMessageEnv(spec, max_image_side=1600)
    asyncio.run(env.initial_observation())
    assert env._ensure_executor().orig_size == (2480, 3300)


@pytest.mark.parametrize("args", ["[1, 2, 3, 4]", "7"])
def test_malformed_tool_arguments_do_not_raise(args):
    parse_tool_calls({"tool_calls": [{"id": "1", "function": {"name": "crop_zoom", "arguments": args}}]})


def test_unneeded_crops_do_not_raise_the_reward(tmp_path):
    s = sample(tmp_path, body_page(), code="B2")  # image_complexity >= 0.45
    spec = GEN.generate(s, 0.3, random.Random(1), forced_task_type="full_ocr", forced_format="json_lines")
    lines = [ln.text for _, _, ln in s.annotation.all_lines()]
    answer = json.dumps({"lines": lines[:26]})

    def run(n_crops: int) -> float:
        env = MultiTurnOCREnv(OCRDataset([s]), max_turns=5)
        env.reset(task_spec=spec)
        for k in range(n_crops):
            env.step("<tool_call>" + json.dumps({"name": "crop_zoom", "arguments": {"x0": 100 + 200 * k, "y0": 100 + 250 * k, "x1": 400 + 200 * k, "y1": 300 + 250 * k}}) + "</tool_call>")
        return env.step(answer).reward

    assert run(3) <= run(0)


# ---- verifiers ----------------------------------------------------------------

def test_decimal_comma_prices_are_parsed_as_written():
    ann = OCRAnnotation(objects=[Text(lines=[TextLine(text="Café € 2,90"), TextLine(text="Menu € 12,50")])])
    cands = extract_numeric_reasoning_candidates(ann)
    assert not cands or cands[0]["values"] == [2.9, 12.5]
