"""Comprehensive regression tests verifying bug fixes across VeriRead core, tools, rewards, adapters, and CLI docs."""
from __future__ import annotations

import asyncio
import inspect
import json
import random
import re
import sys
import types
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from PIL import Image

from veriread import (
    MultiTurnOCREnv,
    OCRAnnotation,
    OCRDataset,
    OCRSample,
    Point,
    RewardEngine,
    TaskGenerator,
    Text,
    TextLine,
    build_turn_loss_masks,
    detect_repetition_loop,
    polygon_iou,
    render_target,
    score_image_complexity,
    validate_json_schema,
)
from veriread.adapters.fireworks_adapter import AdaptiveTaskSampler, build_veriread_train_rows
from veriread.adapters.openenv_adapter import _DATASET_CACHE, _load_default_dataset
from veriread.adapters.openrouter_runner import run_episode_openrouter
from veriread.adapters.tinker_adapter import OCRMessageEnv, OCRRLDataset
from veriread.formats import DynamicSchemaSpec
from veriread.rl_hygiene import run_episode_async
from veriread.tasks import TaskSpec
from veriread.tools import TOOL_SYSTEM_PROMPT, ToolCall, VisualToolExecutor
from veriread.verifiers import corrupt_transcript


def _box(x0: float, y0: float, x1: float, y1: float) -> list[Point]:
    return [Point(x=x0, y=y0), Point(x=x1, y=y0), Point(x=x1, y=y1), Point(x=x0, y=y1)]


def _make_sample(
    tmp_path: Path,
    name: str = "doc",
    code: str = "A1",
    size: tuple[int, int] = (3200, 2400),
    n_lines: int = 30,
) -> OCRSample:
    img_p = tmp_path / f"{code}_{name}.png"
    Image.new("RGB", size, (255, 255, 255)).save(img_p)
    objs = [
        Text(
            type="paragraph",
            language="en",
            script="Latn",
            colors=["#112233"],
            lines=[
                TextLine(
                    text=f"Item {i:02d}: Invoice amount ${(i + 1) * 12.50:.2f}",
                    polygon=_box(10, 2 + i * 3, 85, 4 + i * 3),
                )
            ],
        )
        for i in range(n_lines)
    ]
    ann = OCRAnnotation(objects=objs)
    meta = {"id": name, "code": code, "width": size[0], "height": size[1]}
    return OCRSample(f"{code}__{name}", code, img_p, ann, meta, score_image_complexity(ann, code, meta))


def test_dataset_max_samples_and_openenv_loader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    s1 = _make_sample(tmp_path, "s1", "A1", (800, 600), n_lines=2)
    s2 = _make_sample(tmp_path, "s2", "A2", (800, 600), n_lines=2)
    s3 = _make_sample(tmp_path, "s3", "A3", (800, 600), n_lines=2)

    manifest = tmp_path / "manifest.jsonl"
    rows = [
        {
            "id": f"id{idx}",
            "code": s.code,
            "image_path": str(s.image_path),
            "gt": s.annotation.model_dump(),
            "split": "test",
        }
        for idx, s in enumerate([s1, s2, s3])
    ]
    manifest.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    assert len(OCRDataset.from_manifest_jsonl(manifest, max_samples=0)) == 0
    assert len(OCRDataset.from_manifest_jsonl(manifest, max_samples=2)) == 2

    # Mock `datasets.load_dataset` to verify `OCRDataset.from_hf_dataset(..., max_samples=2)`
    fake_rows = [
        {
            "sample_id": s.sample_id,
            "id": s.meta["id"],
            "code": s.code,
            "image": Image.new("RGB", (64, 64), (255, 255, 255)),
            "gt": json.dumps(s.annotation.model_dump()),
            "width": 64,
            "height": 64,
        }
        for s in (s1, s2, s3)
    ]
    fake_ds_mod = types.ModuleType("datasets")
    fake_ds_mod.load_dataset = lambda *a, **kw: fake_rows  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "datasets", fake_ds_mod)

    assert len(OCRDataset.from_hf_dataset("visheratin/veriread", split="train", cache_dir=tmp_path / "hf", max_samples=0)) == 0
    hf_sub = OCRDataset.from_hf_dataset("visheratin/veriread", split="train", cache_dir=tmp_path / "hf", max_samples=2)
    assert len(hf_sub) == 2

    # OpenEnv _load_default_dataset passes max_samples to HF loader and falls back if manifest split mismatches
    _DATASET_CACHE.clear()
    monkeypatch.setenv("VERIREAD_DATASET", str(manifest))
    monkeypatch.setenv("VERIREAD_SPLIT", "train")  # manifest rows are all split="test", should fallback cleanly
    monkeypatch.setenv("VERIREAD_MAX_SAMPLES", "2")
    oe_manifest_ds = _load_default_dataset()
    assert len(oe_manifest_ds) == 2


def test_image_pixel_cap_is_finite() -> None:
    assert Image.MAX_IMAGE_PIXELS is not None
    assert Image.MAX_IMAGE_PIXELS >= 200_000_000


def test_concave_and_bowtie_polygon_iou() -> None:
    concave_l = [
        Point(x=10, y=10),
        Point(x=50, y=10),
        Point(x=50, y=30),
        Point(x=30, y=30),
        Point(x=30, y=50),
        Point(x=10, y=50),
    ]
    assert polygon_iou(concave_l, concave_l) == pytest.approx(1.0, abs=1e-3)

    full_sq = _box(10, 10, 50, 50)
    # L-shape area = 40*40 - 20*20 = 1200; square area = 1600 -> exact IoU = 1200 / 1600 = 0.75
    assert polygon_iou(concave_l, full_sq) == pytest.approx(0.75, abs=0.015)

    bowtie = [Point(x=0, y=0), Point(x=40, y=40), Point(x=40, y=0), Point(x=0, y=40)]
    assert polygon_iou(bowtie, bowtie) == pytest.approx(1.0, abs=1e-2)
    assert polygon_iou(bowtie, _box(0, 0, 40, 40)) == pytest.approx(0.50, abs=0.02)

    collinear_sq = [
        Point(x=0, y=0),
        Point(x=20, y=0),
        Point(x=40, y=0),
        Point(x=40, y=40),
        Point(x=0, y=40),
    ]
    assert polygon_iou(collinear_sq, _box(0, 0, 40, 40)) == pytest.approx(1.0, abs=1e-6)


def test_dynamic_schema_colors_prompt_matches_json_schema() -> None:
    dspec = DynamicSchemaSpec(
        root_key="items",
        text_key="text",
        box_key="bbox",
        box_kind="bbox",
        coord_scale="norm1000",
        extra_fields=["colors", "type"],
    )
    desc = dspec.prompt_description((1000, 800))
    assert '"colors": ["#RRGGBB", ...] | null' in desc
    ann = OCRAnnotation(objects=[Text(type="heading", colors=["#FF00AA"], lines=[TextLine(text="Hi", polygon=_box(10, 10, 30, 20))])])
    rendered = json.loads(render_target(ann, "json_schema_strict", (1000, 800), dspec))
    assert validate_json_schema(rendered, dspec.to_json_schema((1000, 800))) == []


def test_sync_task_pixel_size_updates_target_text_and_strict_schema_prompt(tmp_path: Path) -> None:
    samp = _make_sample(tmp_path, "big", "A1", size=(3200, 2400), n_lines=6)
    ds = OCRDataset([samp])
    env = MultiTurnOCREnv(ds, max_image_side=1600)
    gen = TaskGenerator(dataset=ds)

    obs_px = env.reset(seed=0, sample=samp, task_type="grounded_ocr", output_format="json_pixels")
    assert "1600x1200" in obs_px.user_prompt
    assert env.current_task is not None
    res_px = env.step(env.current_task.target_text or "")
    assert res_px.reward == pytest.approx(1.0)
    assert res_px.info["reward_breakdown"]["geometry_reward"] == pytest.approx(1.0)

    # Strict schema with pixel coordinates must also update embedded JSON Schema maximum & target_text
    found_pixel_schema = False
    for seed in range(60):
        sp = gen.generate(samp, 0.85, random.Random(seed), forced_task_type="strict_schema_ocr")
        if sp.dynamic_spec and sp.dynamic_spec.coord_scale == "pixel" and sp.dynamic_spec.box_key:
            obs_st = env.reset(task_spec=sp)
            assert '"maximum": 3200' not in obs_st.user_prompt
            assert '"maximum": 1600' in obs_st.user_prompt
            assert env.current_task is not None and env.current_task.json_schema is not None
            errs = validate_json_schema(
                json.loads(env.current_task.target_text or "{}"),
                env.current_task.json_schema,
            )
            assert errs == []
            res_st = env.step(env.current_task.target_text or "")
            assert res_st.reward == pytest.approx(1.0)
            found_pixel_schema = True
            break
    assert found_pixel_schema

    # Tool feedback messages report [0, 1000] coordinates instead of native 3200x2400 pixels
    env.reset(seed=0, sample=samp, task_type="grounded_ocr", output_format="json_pixels")
    step_tools = env.step(
        '<tool_call>{"name": "crop_zoom", "arguments": {"x0": 500, "y0": 500, "x1": 1000, "y1": 1000}}</tool_call>'
        '<tool_call>{"name": "highlight_box", "arguments": {"x0": 100, "y0": 200, "x1": 300, "y1": 400}}</tool_call>'
        '<tool_call>{"name": "mask_region", "arguments": {"x0": 0, "y0": 0, "x1": 100, "y1": 100}}</tool_call>'
    )
    assert step_tools.observation is not None
    msgs = [fb["message"] for fb in step_tools.observation.tool_feedback]
    assert "[500,500,1000,1000] (0..1000 frame)" in msgs[0]
    assert "[100,200,300,400] (0..1000 frame)" in msgs[1]
    assert "[0,0,100,100] (0..1000 frame" in msgs[2]


def test_visual_tool_executor_o2_orientation_matrix_and_no_border_compounding(tmp_path: Path) -> None:
    samp = _make_sample(tmp_path, "orient", "B2", size=(600, 400), n_lines=2)
    ex = VisualToolExecutor(samp.image_path)

    # 1. Non-commutative D4 orientations: M_h * R_90 != R_90 * M_h
    ex.execute(ToolCall("rotate_view", {"angle_deg": 90}), turn=1, encode_data_url=False)
    ex.execute(ToolCall("flip_view", {"direction": "horizontal"}), turn=1, encode_data_url=False)
    c1 = ex.execute(ToolCall("crop_zoom", {"x0": 0, "y0": 0, "x1": 300, "y1": 300}), turn=1, encode_data_url=False)

    ex.execute(ToolCall("reset_view", {}), turn=2, encode_data_url=False)
    ex.execute(ToolCall("flip_view", {"direction": "horizontal"}), turn=2, encode_data_url=False)
    ex.execute(ToolCall("rotate_view", {"angle_deg": 90}), turn=2, encode_data_url=False)
    c2 = ex.execute(ToolCall("crop_zoom", {"x0": 0, "y0": 0, "x1": 300, "y1": 300}), turn=2, encode_data_url=False)
    assert c1.record is not None and c2.record is not None
    assert not c1.record.is_duplicate and not c2.record.is_duplicate

    # 2. Arbitrary-angle rotations compose on orig without compounding black border growth
    ex_rot = VisualToolExecutor(samp.image_path)
    ex_rot.execute(ToolCall("rotate_view", {"angle_deg": 15}), turn=1, encode_data_url=False)
    r_back = ex_rot.execute(ToolCall("rotate_view", {"angle_deg": -15}), turn=2, encode_data_url=False)
    assert r_back.image_size == (600, 400)

    # 3. Dihedral equivalence: rotate_view(180) + flip_view("vertical") == mirror_h
    eng = RewardEngine()
    ex_mir = VisualToolExecutor(samp.image_path, image_transform="mirror_h")
    ex_mir.execute(ToolCall("rotate_view", {"angle_deg": 180}), turn=1, encode_data_url=False)
    ex_mir.execute(ToolCall("flip_view", {"direction": "vertical"}), turn=1, encode_data_url=False)
    # In upright un-mirrored frame, line 0 sits at x=10..85, y=2..4 -> [100..850, 20..40]
    ex_mir.execute(ToolCall("crop_zoom", {"x0": 100, "y0": 10, "x1": 850, "y1": 60}), turn=2, encode_data_url=False)

    from veriread.transforms import transform_annotation

    tr_ann = transform_annotation(samp.annotation, "mirror_h")
    sp_mir = TaskSpec(
        task_id="mir_trap",
        sample_id=samp.sample_id,
        code=samp.code,
        image_path=str(samp.image_path),
        image_size=(600, 400),
        task_type="orientation_trap",
        output_format="plain_text",
        prompt="Read",
        image_complexity=0.6,
        task_complexity=0.7,
        image_transform="mirror_h",
        target_annotation=tr_ann,
    )
    rb = eng.score(
        sp_mir,
        render_target(tr_ann, "plain_text"),
        tool_calls_used=3,
        tool_history=ex_mir.history,
    )
    assert rb.details["fixed_orientation"] is True
    assert rb.details["grounded_hits"] == 1
    assert rb.details["empty_crops"] == 0
    assert rb.tool_bonus == 0.0


def test_verify_correct_anti_hedging_truncation_excerpt_note_and_corruptions(tmp_path: Path) -> None:
    eng = RewardEngine()
    clean_lines = [f"Line {i:02d}: Customer order reference #{1000 + i}" for i in range(15)]
    draft_lines = list(clean_lines)
    draft_lines[4] = "Line 04: Customer order reference #10O4"

    sp_vc = TaskSpec(
        task_id="vc_test",
        sample_id="s1",
        code="A1",
        image_path="",
        image_size=(1200, 900),
        task_type="ocr_verify_correct",
        output_format="vqa_json",
        prompt="Verify",
        image_complexity=0.5,
        task_complexity=0.7,
        target_vqa={
            "kind": "verify_correct",
            "status": "corrected",
            "draft_text": "\n".join(draft_lines),
            "clean_text": "\n".join(clean_lines),
        },
    )

    # 1. Confusable multi-line hedging blocked
    hedged = (
        draft_lines[:4]
        + [
            "Line 04: Customer order reference #1O04",
            "Line 04: Customer order reference #l0O4",
            "Line 04: Customer order reference #1004",
            "Line 04: Customer order reference #1OO4",
        ]
        + draft_lines[5:]
    )
    rb_hedge = eng.score(sp_vc, json.dumps({"status": "corrected", "corrected_text": "\n".join(hedged)}))
    assert rb_hedge.total <= 0.20

    # 2. Deleting 14 of 15 lines blocked
    rb_del = eng.score(sp_vc, json.dumps({"status": "corrected", "corrected_text": clean_lines[4]}))
    assert rb_del.total <= 0.20

    # 3. Genuine repair (line-preserved or space-unwrapped) earns full score
    rb_exact_fix = eng.score(sp_vc, json.dumps({"status": "corrected", "corrected_text": "\n".join(clean_lines)}))
    rb_space_fix = eng.score(sp_vc, json.dumps({"status": "corrected", "corrected_text": " ".join(clean_lines)}))
    assert rb_exact_fix.total == pytest.approx(1.0)
    assert rb_space_fix.total >= 0.95

    # 4. >25-line page gets explicit excerpt scope note
    samp_30 = _make_sample(tmp_path, "long30", "A1", size=(1200, 1600), n_lines=30)
    gen = TaskGenerator(dataset=OCRDataset([samp_30]))
    sp_long = gen.generate(samp_30, 0.7, random.Random(3), forced_task_type="ocr_verify_correct")
    assert sp_long.metadata["is_excerpt"] is True
    assert "excerpt of the image" in sp_long.prompt

    # 5. corrupt_transcript never creates adjacent duplicate lines or hardcoded trailing markers
    base_lines = ["Alpha beta gamma", "Delta epsilon zeta", "Eta theta iota", "Kappa lambda mu"]
    for s in range(40):
        corr, edits = corrupt_transcript(base_lines, random.Random(s), n_edits=2)
        cl = corr.splitlines()
        for k in range(len(cl) - 1):
            assert cl[k] != cl[k + 1], f"Adjacent dup_line found: {cl} ({edits})"
        assert not any(corr.endswith(tag) for tag in (" Inc.", " 2024", " REF", " TOTAL", " PAGE", " X"))


def test_grounded_tool_boxes_on_vqa_and_verify_tasks(tmp_path: Path) -> None:
    # Build a 2-object, 10-line document so vqa_reading_order (requires <= 3 objects) also triggers directly
    img_p = tmp_path / "A1_vqa_boxes.png"
    Image.new("RGB", (1600, 1200), (255, 255, 255)).save(img_p)
    lines_a = [
        TextLine(
            text=f"Item {i:02d}: Invoice amount ${(i + 1) * 12.50:.2f}",
            polygon=_box(10, 2 + i * 4, 85, 4 + i * 4),
        )
        for i in range(5)
    ]
    lines_b = [
        TextLine(
            text=f"Item {i:02d}: Invoice amount ${(i + 1) * 12.50:.2f}",
            polygon=_box(10, 2 + i * 4, 85, 4 + i * 4),
        )
        for i in range(5, 10)
    ]
    ann = OCRAnnotation(
        objects=[
            Text(type="paragraph", language="en", script="Latn", colors=["#112233"], lines=lines_a),
            Text(type="paragraph", language="en", script="Latn", colors=["#112233"], lines=lines_b),
        ]
    )
    meta = {"id": "vqa_boxes", "code": "A1", "width": 1600, "height": 1200}
    samp = OCRSample("A1__vqa_boxes", "A1", img_p, ann, meta, score_image_complexity(ann, "A1", meta))
    ds = OCRDataset([samp])
    gen = TaskGenerator(dataset=ds)
    eng = RewardEngine()

    for ttype in ("vqa_reading_order", "vqa_spatial", "vqa_attribute", "vqa_numeric_reasoning", "ocr_verify_correct"):
        sp = gen.generate(samp, 0.65, random.Random(11), forced_task_type=ttype)
        assert sp.task_type == ttype
        has_ev = bool(sp.metadata.get("evidence_box_norm100") or sp.metadata.get("evidence_boxes_norm100"))
        assert has_ev, f"Missing evidence box metadata on {ttype}: {sp.metadata}"
        assert sp.metadata.get("gt_boxes_norm100"), f"Missing gt_boxes_norm100 on {ttype}"

        ev = sp.metadata.get("evidence_box_norm100") or sp.metadata["evidence_boxes_norm100"][0]
        ex = VisualToolExecutor(samp.image_path)
        ex.execute(
            ToolCall("crop_zoom", {"x0": ev[0] * 10, "y0": ev[1] * 10, "x1": ev[2] * 10, "y1": ev[3] * 10}),
            turn=1,
            encode_data_url=False,
        )
        ex.execute(
            ToolCall("crop_zoom", {"x0": ev[0] * 10, "y0": max(0, ev[1] * 10 - 10), "x1": ev[2] * 10, "y1": min(1000, ev[3] * 10 + 10)}),
            turn=2,
            encode_data_url=False,
        )
        gold = sp.target_text if sp.target_text is not None else str((sp.target_vqa or {}).get("answer", ""))
        rb = eng.score(sp, gold, tool_calls_used=2, tool_history=ex.history)
        assert rb.details["grounded_hits"] == 2
        assert rb.details["empty_crops"] == 0
        assert rb.tool_bonus == 0.0

        # Cropping pure empty bottom margin (y=950..995, far below 10 lines at y=20..400) is penalized as empty_crop
        ex_blank = VisualToolExecutor(samp.image_path)
        ex_blank.execute(ToolCall("crop_zoom", {"x0": 10, "y0": 950, "x1": 90, "y1": 995}), turn=1, encode_data_url=False)
        rb_blank = eng.score(sp, gold, tool_calls_used=1, tool_history=ex_blank.history)
        assert rb_blank.details["empty_crops"] == 1
        assert rb_blank.tool_bonus < 0.0


def test_vqa_numeric_extraction_and_yes_no_anti_hedging() -> None:
    eng = RewardEngine()

    def _num_spec(kind: str, ans: str, ans_f: float | None = None) -> TaskSpec:
        tvqa: dict[str, Any] = {"kind": kind, "answer": ans, "tol": 0.01 if kind == "float" else 0}
        if ans_f is not None:
            tvqa["answer_float"] = ans_f
        return TaskSpec(
            task_id="n", sample_id="s", code="A1", image_path="", image_size=None,
            task_type="vqa_numeric_reasoning", output_format="vqa_short", prompt="",
            image_complexity=0.4, task_complexity=0.4, target_vqa=tvqa,
        )

    sp_sum = _num_spec("float", "7.75", 7.75)
    assert eng.score(sp_sum, "$3.50 + $4.25 = $7.75").total == 1.0
    assert eng.score(sp_sum, "3.50 + 4.25 = **7.75**").total == 1.0
    assert eng.score(sp_sum, "Items are 3.50 and 4.25. Final answer: $7.75.").total == 1.0

    sp_thou = _num_spec("float", "1250.5", 1250.5)
    assert eng.score(sp_thou, "$1,250.50").total == 1.0

    sp_cnt = _num_spec("int", "3")
    assert eng.score(sp_cnt, "There are 3 values strictly greater than 50.").total == 1.0
    assert eng.score(sp_cnt, "Values > 50: **3**").total == 1.0
    assert eng.score(sp_cnt, "3.5").total == 0.0

    sp_yn = TaskSpec(
        task_id="yn", sample_id="s", code="A1", image_path="", image_size=None,
        task_type="vqa_presence", output_format="vqa_short", prompt="",
        image_complexity=0.3, task_complexity=0.2, target_vqa={"kind": "yes_no", "answer": "yes"},
    )
    assert eng.score(sp_yn, "Yes.").total == 1.0
    assert eng.score(sp_yn, "**Yes**").total == 1.0
    assert eng.score(sp_yn, "yes or no").total == 0.0
    assert eng.score(sp_yn, "Yes / No").total == 0.0


def test_fenced_json_and_json_pixels_not_flagged_as_repetition_loop(tmp_path: Path) -> None:
    samp = _make_sample(tmp_path, "json_loop", "A1", size=(1600, 1200), n_lines=25)
    gen = TaskGenerator()
    eng = RewardEngine()

    sp_px = gen.generate(samp, 0.85, random.Random(1), forced_task_type="grounded_ocr", forced_format="json_pixels")
    pretty_px = json.dumps(json.loads(sp_px.target_text or "{}"), indent=2)
    rb_px = eng.score(sp_px, pretty_px)
    assert rb_px.details["repetition_loop"] is False
    assert rb_px.total == pytest.approx(1.0)

    sp_can = gen.generate(samp, 0.85, random.Random(2), forced_task_type="grounded_ocr", forced_format="json_canonical")
    fenced_can = "```json\n" + json.dumps(json.loads(sp_can.target_text or "{}"), indent=2) + "\n```"
    rb_can = eng.score(sp_can, fenced_can)
    assert rb_can.details["repetition_loop"] is False
    assert rb_can.total == pytest.approx(1.0)

    # Genuine nested JSON repetition loop (>= 8 items with >= 6 identical line objects) IS detected
    dup_obj = {
        "objects": [
            {
                "type": "paragraph",
                "lines": [{"text": "Stuck decoding line", "polygon": [[10, 10], [50, 10], [50, 20], [10, 20]]}] * 10,
            }
        ]
    }
    is_loop, pen = detect_repetition_loop("```json\n" + json.dumps(dup_obj) + "\n```", is_structured_json=True)
    assert is_loop is True and pen > 0.0


def test_multi_tool_chat_protocol_and_skipped_call_ids_across_runners_and_adapters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    samp = _make_sample(tmp_path, "chat_proto", "A1", size=(1200, 900), n_lines=3)
    ds = OCRDataset([samp])
    gen = TaskGenerator(dataset=ds)
    sp = gen.generate(samp, 0.3, random.Random(0), forced_task_type="vqa_count")
    gold_ans = str((sp.target_vqa or {})["answer"])

    four_tool_msg = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": f"call_{k}",
                "type": "function",
                "function": {
                    "name": "crop_zoom",
                    "arguments": json.dumps({"x0": 100, "y0": 20 + k * 25, "x1": 800, "y1": 50 + k * 25}),
                },
            }
            for k in range(4)
        ],
    }
    final_msg = {"role": "assistant", "content": gold_ans}
    canned = [
        {"choices": [{"message": four_tool_msg}], "usage": {"prompt_tokens": 10, "completion_tokens": 10}},
        {"choices": [{"message": final_msg}], "usage": {"prompt_tokens": 20, "completion_tokens": 5}},
    ]

    def _assert_valid_tool_ordering(messages: list[dict[str, Any]]) -> None:
        # Locate assistant message with tool_calls
        asst_idx = next(i for i, m in enumerate(messages) if m.get("role") == "assistant" and m.get("tool_calls"))
        # Next 4 messages MUST all be role == "tool" matching call_0..call_3 consecutively (no interleaved user!)
        tool_slice = messages[asst_idx + 1 : asst_idx + 5]
        assert [m["role"] for m in tool_slice] == ["tool", "tool", "tool", "tool"]
        assert [m["tool_call_id"] for m in tool_slice] == ["call_0", "call_1", "call_2", "call_3"]
        assert "Skipped" in str(tool_slice[3]["content"])
        # Followed by a single role == "user" message carrying the 3 tool images
        after_tools = messages[asst_idx + 5]
        assert after_tools["role"] == "user"
        img_parts = [p for p in after_tools["content"] if isinstance(p, dict) and p.get("type") == "image_url"]
        assert len(img_parts) == 3

    # 1. run_episode_async
    idx_async = {"i": 0}

    def _fake_sync_chat(*_a: Any, **_kw: Any) -> dict[str, Any]:
        r = canned[idx_async["i"]]
        idx_async["i"] += 1
        return r

    with patch("veriread.rl_hygiene._sync_chat_completion", side_effect=_fake_sync_chat):
        ep_async = asyncio.run(run_episode_async(MultiTurnOCREnv(ds, max_turns=4), model="mock", task_spec=sp))
    assert ep_async["reward"] == 1.0
    _assert_valid_tool_ordering(ep_async["messages"])

    # 2. run_episode_openrouter
    monkeypatch.setenv("OPENROUTER_API_KEY", "dummy-key")
    idx_or = {"i": 0}

    class _FakeResp:
        def __init__(self, payload: dict[str, Any]) -> None:
            self._raw = json.dumps(payload).encode("utf-8")

        def read(self) -> bytes:
            return self._raw

        def __enter__(self) -> "_FakeResp":
            return self

        def __exit__(self, *_: Any) -> None:
            pass

    def _fake_urlopen(*_a: Any, **_kw: Any) -> _FakeResp:
        r = canned[idx_or["i"]]
        idx_or["i"] += 1
        return _FakeResp(r)

    with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        ep_or = run_episode_openrouter(MultiTurnOCREnv(ds, max_turns=4), model="mock", task_spec=sp)
    assert ep_or["reward"] == 1.0
    _assert_valid_tool_ordering(ep_or["messages"])

    # 3. Tinker OCRMessageEnv.step answers all 4 tool_call_ids (3 executed + 1 skipped)
    t_env = OCRMessageEnv(sp, max_turns=4, max_tool_calls=8)
    asyncio.run(t_env.initial_observation())
    t_step = asyncio.run(t_env.step(dict(four_tool_msg)))
    assert not t_step.episode_done
    tool_msgs = [m for m in t_step.next_messages if m.get("role") == "tool"]
    assert [m.get("tool_call_id") for m in tool_msgs] == ["call_0", "call_1", "call_2", "call_3"]
    assert "Skipped" in tool_msgs[3]["content"][0]["text"]

    # 4. build_turn_loss_masks with a chat_template tokenizer masks role headers & tool observations
    class _ChatMLDummyTok:
        chat_template = "chatml"

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [ord(c) for c in text]

        def apply_chat_template(
            self,
            msgs: list[dict[str, Any]],
            tokenize: bool = True,
            add_generation_prompt: bool = False,
        ) -> list[int]:
            s = "".join(f"<|{m['role']}|>\n{m['content']}<|end|>\n" for m in msgs)
            if add_generation_prompt:
                s += "<|assistant|>\n"
            return self.encode(s)

    tok = _ChatMLDummyTok()
    mask_out = build_turn_loss_masks(ep_async["messages"], tokenizer=tok)
    assert len(mask_out["input_ids"]) == len(mask_out["loss_mask"])
    decoded_trainable = "".join(chr(t) for t, m in zip(mask_out["input_ids"], mask_out["loss_mask"]) if m == 1)
    assert "<|system|>" not in decoded_trainable
    assert "<|user|>" not in decoded_trainable
    assert "<|tool|>" not in decoded_trainable
    assert "<|assistant|>" not in decoded_trainable  # assistant role header masked to 0!
    assert gold_ans in decoded_trainable


def test_rl_adapters_curriculum_metrics_and_max_turns_tool_guards(tmp_path: Path) -> None:
    s_hard = _make_sample(tmp_path, "hard", "B15", size=(3200, 2400), n_lines=25)
    s_easy = _make_sample(tmp_path, "easy", "A1", size=(800, 600), n_lines=2)
    ds = OCRDataset([s_hard, s_easy])

    # 1. build_veriread_train_rows stratifies categories and never emits single-turn orientation_trap
    rows = build_veriread_train_rows(ds, num_rows=120, seed=17, single_turn_prob=0.5)
    assert {r["task"].code for r in rows[:20]} == {"A1", "B15"}
    assert all(not (not r["enable_tools"] and r["task"].task_type == "orientation_trap") for r in rows)

    # 2. AdaptiveTaskSampler stratifies across categories
    sampler = AdaptiveTaskSampler(ds, num_rows=100, single_turn_prob=0.5)
    resolved_codes = {sampler.resolve_row({"id": f"r{i}", "slot_idx": i, "seed": i + 1})[0].code for i in range(20)}
    assert resolved_codes == {"A1", "B15"}

    # 3. Tinker OCRMessageEnv metric gates & base_total
    gen = TaskGenerator(dataset=ds)
    sp_px = gen.generate(s_easy, 0.85, random.Random(1), forced_task_type="grounded_ocr", forced_format="json_pixels")
    env_px = OCRMessageEnv(sp_px, max_turns=2)
    asyncio.run(env_px.initial_observation())
    res_px = asyncio.run(env_px.step({"role": "assistant", "content": env_px.task.target_text}))
    assert "reward/geometry" in res_px.metrics and res_px.metrics["reward/geometry"] == pytest.approx(1.0)
    assert "reward/base_total" in res_px.metrics

    sp_md = gen.generate(s_easy, 0.5, random.Random(2), forced_task_type="full_ocr", forced_format="markdown")
    env_md = OCRMessageEnv(sp_md, max_turns=2)
    asyncio.run(env_md.initial_observation())
    res_md = asyncio.run(env_md.step({"role": "assistant", "content": env_md.task.target_text}))
    assert "reward/grouping" not in res_md.metrics

    sp_blk = gen.generate(s_easy, 0.75, random.Random(3), forced_task_type="full_ocr", forced_format="json_blocks")
    env_blk = OCRMessageEnv(sp_blk, max_turns=2)
    asyncio.run(env_blk.initial_observation())
    res_blk = asyncio.run(env_blk.step({"role": "assistant", "content": env_blk.task.target_text}))
    assert "reward/attribute" in res_blk.metrics and "reward/grouping" in res_blk.metrics

    # 4. max_turns=1 or max_tool_calls=0 disables tool advertisement even when enable_tools=True
    m_env_1 = MultiTurnOCREnv(ds, max_turns=1, enable_tools=True)
    obs_1 = m_env_1.reset(seed=0)
    assert obs_1.tools == [] and obs_1.system_prompt != TOOL_SYSTEM_PROMPT

    m_env_0 = MultiTurnOCREnv(ds, max_turns=5, enable_tools=True, max_tool_calls=0)
    obs_0 = m_env_0.reset(seed=0)
    assert obs_0.tools == [] and obs_0.system_prompt != TOOL_SYSTEM_PROMPT

    tk_env_0 = OCRMessageEnv(sp_md, max_turns=5, enable_tools=True, max_tool_calls=0)
    init_msgs_0 = asyncio.run(tk_env_0.initial_observation())
    assert init_msgs_0[0]["content"] != TOOL_SYSTEM_PROMPT

    # 5. OCRRLDataset incremental transcript rebalancing via byte offset
    tlog = tmp_path / "eval_transcripts.jsonl"
    rl_ds = OCRRLDataset(
        dataset=ds,
        batch_size=2,
        group_size=2,
        num_batches=4,
        adaptive_rebalance=True,
        eval_transcript_log_path=str(tlog),
        eval_size=4,
    )
    entries = [
        json.dumps({"task_type": "vqa_count", "task_complexity": 0.25, "reward_breakdown": {"total": 0.2}})
        for _ in range(4)
    ]
    tlog.write_text("\n".join(entries) + "\n", encoding="utf-8")
    rl_ds.get_batch(0)
    assert rl_ds._eval_passes_seen == 1
    first_offset = rl_ds._transcript_byte_offset
    assert first_offset == tlog.stat().st_size
    # Second get_batch without new lines does not re-trigger rebalance
    rl_ds.get_batch(1)
    assert rl_ds._eval_passes_seen == 1


def test_eval_frontier_models_telemetry_and_reproduce_md_cli_flags() -> None:
    import examples.eval_frontier_models as efm

    sp = TaskSpec(
        task_id="t1", sample_id="s1", code="A1", image_path="", image_size=None,
        task_type="vqa_count", output_format="vqa_short", prompt="",
        image_complexity=0.4, task_complexity=0.3, target_vqa={"kind": "int", "answer": "3"},
    )
    fake_step = types.SimpleNamespace(
        reward=0.85,
        info={
            "turns_used": 2,
            "tool_calls_used": 2,
            "reward_breakdown": {
                "total": 0.85,
                "base_total": 1.0,
                "format_reward": 1.0,
                "vqa_reward": 1.0,
                "tool_bonus": -0.15,
                "details": {"grounded_hits": 2, "repetition_loop": False},
            },
        },
    )
    rec = efm._finalize_episode_record(
        spec=sp,
        model="gpt-5",
        wire_model="gpt-5",
        resolved_provider="openai",
        reasoning_effort="high",
        step_res=fake_step,
        error_str="",
        prompt_tokens=100,
        completion_tokens=20,
        elapsed=1.2,
    )
    assert rec["grounded_tool_hits"] == 2
    assert rec["reward_base_total"] == pytest.approx(1.0)
    summary = efm.summarize_results([rec])
    assert summary["grounded_tool_hits"] == pytest.approx(2.0)
    assert summary["reward_base_total"] == pytest.approx(1.0)

    # Verify every `modal run ...` command in REPRODUCE.md uses real local_entrypoint parameter names
    repro_text = (Path(__file__).resolve().parents[1] / "REPRODUCE.md").read_text(encoding="utf-8")
    fake_modal = types.ModuleType("modal")

    class _DummyModalObj:
        def __getattr__(self, _name: str) -> Any:
            return lambda *a, **kw: self

        def __call__(self, *a: Any, **kw: Any) -> Any:
            if a and callable(a[0]) and not kw:
                return a[0]
            return lambda fn: fn

    fake_modal.App = lambda *a, **kw: _DummyModalObj()  # type: ignore[attr-defined]
    fake_modal.Volume = _DummyModalObj()  # type: ignore[attr-defined]
    fake_modal.Image = _DummyModalObj()  # type: ignore[attr-defined]
    fake_modal.Secret = _DummyModalObj()  # type: ignore[attr-defined]
    fake_modal.Retries = _DummyModalObj()  # type: ignore[attr-defined]

    with patch.dict(sys.modules, {"modal": fake_modal}):
        import importlib

        m_fw = importlib.import_module("examples.modal_train_fireworks")
        m_tk = importlib.import_module("examples.modal_train_tinker")
        m_ex = importlib.import_module("examples.modal_eval_external")

    entrypoints = {
        "examples/modal_train_fireworks.py": set(inspect.signature(m_fw.main).parameters.keys()),
        "examples/modal_train_tinker.py": set(inspect.signature(m_tk.main).parameters.keys()),
        "examples/modal_eval_external.py": set(inspect.signature(m_ex.main).parameters.keys()),
    }

    collapsed = re.sub(r"\\\s*\n\s*", " ", repro_text)
    matched_scripts = 0
    for line in collapsed.splitlines():
        if "modal run" not in line:
            continue
        for script_rel, valid_params in entrypoints.items():
            if script_rel in line:
                matched_scripts += 1
                after_script = line.split(script_rel, 1)[1]
                flags = re.findall(r"(?:^|\s)--([a-zA-Z0-9_-]+)", after_script)
                assert flags, f"Expected CLI flags after {script_rel}"
                for fl in flags:
                    py_param = fl.replace("-", "_")
                    assert py_param in valid_params, (
                        f"REPRODUCE.md flag --{fl} ({py_param}) not in {script_rel} main({sorted(valid_params)})"
                    )
    assert matched_scripts == 3


def test_tight_whole_image_grounding_training_shaping_and_boosts(tmp_path: Path) -> None:
    """Whole-image tight grounding shaping sharpens high-IoU gradient & penalizes bloat while keeping eval total unchanged."""
    from veriread.adapters.fireworks_adapter import AdaptiveTaskSampler
    from veriread.rl_hygiene import apply_tight_grounding_training_reward, build_grounding_task_boosts
    from veriread.schema import OCRAnnotation, Point, Text, TextLine
    from veriread.tasks import TaskSpec

    img_p = tmp_path / "doc.png"
    Image.new("RGB", (400, 300), color=(255, 255, 255)).save(img_p)

    gt_poly = [Point(x=10.0, y=20.0), Point(x=50.0, y=20.0), Point(x=50.0, y=24.0), Point(x=10.0, y=24.0)]
    gt_ann = OCRAnnotation(objects=[Text(type="paragraph", lines=[TextLine(text="Hello World", polygon=gt_poly)])])
    task = TaskSpec(
        task_id="t_tight",
        sample_id="s1",
        code="A1",
        image_path=str(img_p),
        image_size=(400, 300),
        task_type="grounded_ocr",
        output_format="json_canonical",
        prompt="Extract text and boxes.",
        image_complexity=0.5,
        task_complexity=0.8,
        target_annotation=gt_ann,
    )

    def _pred_json(y0: float, y1: float, x0: float = 10.0, x1: float = 50.0) -> str:
        return json.dumps({
            "objects": [{
                "type": "paragraph",
                "lines": [{
                    "text": "Hello World",
                    "polygon": [{"x": x0, "y": y0}, {"x": x1, "y": y0}, {"x": x1, "y": y1}, {"x": x0, "y": y1}],
                }],
            }]
        })

    eng = RewardEngine()
    # 1. Tight exact box (IoU=1.0)
    rb_exact = eng.score(task, _pred_json(20.0, 24.0))
    # 2. Vertically bloated loose box (2x tall, IoU=0.50)
    rb_loose = eng.score(task, _pred_json(18.0, 26.0))
    # 3. 10x scale bug (0-1000 instead of 0-100, IoU=0.0)
    rb_scale = eng.score(task, _pred_json(200.0, 240.0, 100.0, 500.0))

    assert rb_exact.details["tight_poly_iou"] == pytest.approx(1.0, abs=1e-3)
    assert rb_loose.details["mean_poly_iou"] == pytest.approx(0.5, abs=0.02)
    assert rb_loose.details["tight_poly_iou"] < 0.30  # convex + vertical bloat penalty
    assert rb_loose.details["mean_bloat"] > 0.5
    assert rb_scale.details["tight_poly_iou"] == 0.0

    # Training reward creates a much stronger gap between loose and exact than raw eval total
    raw_gap = rb_exact.total - rb_loose.total
    train_exact = apply_tight_grounding_training_reward(rb_exact, "grounded_ocr", tight_grounding_weight=0.55)
    train_loose = apply_tight_grounding_training_reward(rb_loose, "grounded_ocr", tight_grounding_weight=0.55)
    train_scale = apply_tight_grounding_training_reward(rb_scale, "grounded_ocr", tight_grounding_weight=0.55)
    assert (train_exact - train_loose) > raw_gap * 1.5
    assert train_scale < rb_scale.total - 0.20

    # Non-whole-image tasks (e.g. spot_text) are untouched by whole-image tight_grounding_weight
    assert apply_tight_grounding_training_reward(rb_loose, "spot_text", tight_grounding_weight=0.55) == pytest.approx(rb_loose.total)
    # Disabled weight (0.0) returns exact raw total
    assert apply_tight_grounding_training_reward(rb_loose, "grounded_ocr", tight_grounding_weight=0.0) == pytest.approx(rb_loose.total)

    # AdaptiveTaskSampler applies grounding boosts immediately at step 0 and preserves them after rebalance
    ds = OCRDataset([_make_sample(tmp_path, name=f"s{i}", n_lines=4) for i in range(3)])
    boosts = build_grounding_task_boosts(1.5)
    assert boosts["grounded_ocr"] == pytest.approx(1.5)
    assert boosts["strict_schema_ocr"] > 1.0
    sampler = AdaptiveTaskSampler(ds, num_rows=10, task_type_boosts=boosts)
    assert sampler.task_type_weights["grounded_ocr"] == pytest.approx(1.5)
    sampler.update_from_eval(
        {"grounded_ocr": [0.7, 0.7], "full_ocr": [0.7, 0.7]},
        {"low": [0.7], "mid": [0.7], "high": [0.7], "hard": [0.7]},
    )
    assert sampler.task_type_weights["grounded_ocr"] > sampler.task_type_weights["full_ocr"] * 1.3


def test_fireworks_self_healing_resume_and_wide_complexity(tmp_path: Path) -> None:
    """Verify Fireworks auto-resume archives dataloader.json safely and AdaptiveTaskSampler covers hard images early."""
    import importlib

    from veriread.adapters.fireworks_adapter import AdaptiveTaskSampler, build_veriread_train_slots

    fake_modal = types.ModuleType("modal")

    class _DummyModalObj:
        def __getattr__(self, _name: str) -> Any:
            return lambda *a, **kw: self

        def __call__(self, *a: Any, **kw: Any) -> Any:
            if a and callable(a[0]) and not kw:
                return a[0]
            return lambda fn: fn

    fake_modal.App = lambda *a, **kw: _DummyModalObj()  # type: ignore[attr-defined]
    fake_modal.Volume = _DummyModalObj()  # type: ignore[attr-defined]
    fake_modal.Image = _DummyModalObj()  # type: ignore[attr-defined]
    fake_modal.Secret = _DummyModalObj()  # type: ignore[attr-defined]
    fake_modal.Retries = _DummyModalObj()  # type: ignore[attr-defined]

    with patch.dict(sys.modules, {"modal": fake_modal}):
        m_fw = importlib.reload(importlib.import_module("examples.modal_train_fireworks"))

    # 1. Auto-resume picks up newer checkpoint from dataloader.json, archives manifest, and derives a fresh seed
    log_dir = tmp_path / "run_log"
    log_dir.mkdir()
    dl_payload = {
        "schema_version": 3,
        "checkpoints": {
            "acct/run-1/vr-fw-state-step-185": {"step": 185, "cursor_state": {"data_consumed": 50}},
            "acct/run-1/vr-fw-state-step-190": {"step": 190, "cursor_state": {"data_consumed": 100}},
        },
    }
    (log_dir / "dataloader.json").write_text(json.dumps(dl_payload), encoding="utf-8")

    ckpt, step, new_seed, archived = m_fw._resolve_resume_from_log_dir(
        log_dir,
        init_from_checkpoint="acct/run-0/vr-fw-state-step-180",
        step_offset=180,
        run_name="veriread-small-v15",
        seed=12345,
    )
    assert ckpt == "acct/run-1/vr-fw-state-step-190"
    assert step == 190
    assert new_seed != 12345
    assert archived is True
    assert not (log_dir / "dataloader.json").exists()
    assert (log_dir / "dataloader.pre_resume_step_190.json").is_file()

    # Subsequent retry before a new checkpoint is written still finds step 190 from the archived manifest!
    ckpt2, step2, new_seed2, archived2 = m_fw._resolve_resume_from_log_dir(
        log_dir,
        init_from_checkpoint="acct/run-0/vr-fw-state-step-180",
        step_offset=180,
        run_name="veriread-small-v15",
        seed=12345,
    )
    assert ckpt2 == "acct/run-1/vr-fw-state-step-190"
    assert step2 == 190
    assert new_seed2 == new_seed
    assert archived2 is False

    # 2. Resumed image_complexity_start auto-advances from 0.35 (step 0) to 0.62 (step 180), capped at 0.65
    assert m_fw._compute_effective_ic_start(-1.0, 0) == pytest.approx(0.35)
    assert m_fw._compute_effective_ic_start(-1.0, 180) == pytest.approx(0.62)
    assert m_fw._compute_effective_ic_start(-1.0, 500) == pytest.approx(0.65)
    assert m_fw._compute_effective_ic_start(0.50, 180) == pytest.approx(0.50)

    # 3. Wide-complexity sampling exposes high-complexity images right from early slots (even with ic_start=0.35)
    s_easy = _make_sample(tmp_path, name="easy_ic", n_lines=2)
    s_easy.complexity.score = 0.20
    s_hard = _make_sample(tmp_path, name="hard_ic", n_lines=8)
    s_hard.complexity.score = 0.88
    ds_ic = OCRDataset([s_easy, s_hard])
    sampler = AdaptiveTaskSampler(ds_ic, num_rows=8000, image_complexity_start=0.35, image_complexity_end=0.95)
    slots = build_veriread_train_slots(num_rows=80, seed=777)
    seen_ids = [sampler.resolve_row(row)[0].sample_id for row in slots]
    assert s_hard.sample_id in seen_ids
    assert s_easy.sample_id in seen_ids


