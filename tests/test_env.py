"""Comprehensive unit tests for veriread (Phase 1 + Phase 2)."""
from __future__ import annotations

import json
import random
from pathlib import Path

from PIL import Image

from veriread import (
    CurriculumScheduler,
    MultiTurnOCREnv,
    OCRAnnotation,
    OCRDataset,
    Point,
    RewardEngine,
    TaskGenerator,
    Text,
    TextLine,
    TextStyle,
    build_eval_manifest,
    build_turn_loss_masks,
    compute_trajectory_hygiene,
    detect_repetition_loop,
    load_eval_manifest,
    parse_prediction_to_annotation,
    polygon_iou,
    render_target,
    transform_annotation,
    validate_json_schema,
)
from veriread.adapters import make_trl_reward_fn


def _make_sample_dataset(tmp_path: Path) -> OCRDataset:
    im1 = tmp_path / "easy.png"
    im2 = tmp_path / "hard.png"
    im3 = tmp_path / "notext.png"
    im4 = tmp_path / "receipt_sign.png"
    im5 = tmp_path / "table.png"
    Image.new("RGB", (800, 600), (255, 255, 255)).save(im1)
    Image.new("RGB", (1600, 1200), (20, 20, 20)).save(im2)
    Image.new("RGB", (640, 480), (100, 140, 180)).save(im3)
    Image.new("RGB", (800, 600), (245, 245, 245)).save(im4)
    Image.new("RGB", (900, 500), (255, 255, 255)).save(im5)

    ann_easy = OCRAnnotation(
        objects=[
            Text(
                type="heading",
                language="en",
                script="Latn",
                colors=["#111111"],
                lines=[
                    TextLine(
                        text="QUARTERLY REPORT",
                        polygon=[Point(x=10, y=10), Point(x=60, y=10), Point(x=60, y=18), Point(x=10, y=18)],
                    )
                ],
                style=TextStyle(font_weight="700", text_case="uppercase"),
            ),
            Text(
                type="paragraph",
                language="en",
                script="Latn",
                colors=["#222222"],
                lines=[
                    TextLine(
                        text="Revenue grew 24% year over year.",
                        polygon=[Point(x=10, y=24), Point(x=75, y=24), Point(x=75, y=30), Point(x=10, y=30)],
                    ),
                    TextLine(
                        text="Operating margin reached 18.5%.",
                        polygon=[Point(x=10, y=32), Point(x=70, y=32), Point(x=70, y=38), Point(x=10, y=38)],
                    ),
                ],
            ),
        ]
    )

    hard_lines = []
    for i in range(18):
        y = 10.0 + i * 2.2
        hard_lines.append(
            TextLine(
                text=f"空軍軍官學校 {i+1:02d}:15",
                polygon=[
                    Point(x=12.0, y=y),
                    Point(x=48.0, y=y + 2.5),
                    Point(x=48.0, y=y + 3.8),
                    Point(x=12.0, y=y + 1.3),
                ],
            )
        )
    hard_lines.append(
        TextLine(
            text="",
            illegible=True,
            polygon=[Point(x=60, y=70), Point(x=80, y=70), Point(x=80, y=72), Point(x=60, y=72)],
        )
    )
    ann_hard = OCRAnnotation(
        objects=[
            Text(
                type="sign",
                language="zh-Hant",
                script="Hant",
                colors=["#FFE066"],
                description="amber LED dot-matrix departure board",
                lines=hard_lines,
                style=TextStyle(font_family="dot-matrix", text_orientation="horizontal"),
            )
        ]
    )
    ann_empty = OCRAnnotation(objects=[], no_text=True)

    # Rich receipt + rule sign for numeric reasoning & conditional rule logic tests
    ann_rule = OCRAnnotation(
        objects=[
            Text(
                type="sign",
                language="en",
                script="Latn",
                colors=["#CC0000"],
                lines=[
                    TextLine(
                        text="OPEN 09:00 - 17:00",
                        polygon=[Point(x=10, y=10), Point(x=60, y=10), Point(x=60, y=18), Point(x=10, y=18)],
                    ),
                    TextLine(
                        text="SPEED LIMIT 40",
                        polygon=[Point(x=10, y=22), Point(x=55, y=22), Point(x=55, y=30), Point(x=10, y=30)],
                    ),
                    TextLine(
                        text="NO SMOKING",
                        polygon=[Point(x=10, y=34), Point(x=45, y=34), Point(x=45, y=42), Point(x=10, y=42)],
                    ),
                ],
            ),
            Text(
                type="list_item",
                language="en",
                script="Latn",
                colors=["#111111"],
                lines=[
                    TextLine(
                        text="Espresso $3.50",
                        polygon=[Point(x=10, y=50), Point(x=55, y=50), Point(x=55, y=56), Point(x=10, y=56)],
                    ),
                    TextLine(
                        text="Croissant $4.25",
                        polygon=[Point(x=10, y=58), Point(x=55, y=58), Point(x=55, y=64), Point(x=10, y=64)],
                    ),
                    TextLine(
                        text="Sandwich $9.75",
                        polygon=[Point(x=10, y=66), Point(x=55, y=66), Point(x=55, y=72), Point(x=10, y=72)],
                    ),
                ],
            ),
        ]
    )

    # Geometric table with table_cell blocks (3 rows x 3 cols)
    grid_vals = [
        ["Region", "Q1", "Q2"],
        ["North", "120", "145"],
        ["South", "98", "112"],
    ]
    tbl_objs = []
    for r_i, row in enumerate(grid_vals):
        y0, y1 = 10.0 + r_i * 15.0, 20.0 + r_i * 15.0
        for c_i, val in enumerate(row):
            x0, x1 = 10.0 + c_i * 25.0, 30.0 + c_i * 25.0
            tbl_objs.append(
                Text(
                    type="table_cell",
                    language="en",
                    script="Latn",
                    colors=["#000000"],
                    lines=[
                        TextLine(
                            text=val,
                            polygon=[Point(x=x0, y=y0), Point(x=x1, y=y0), Point(x=x1, y=y1), Point(x=x0, y=y1)],
                        )
                    ],
                )
            )
    ann_table = OCRAnnotation(objects=tbl_objs)

    manifest = tmp_path / "manifest.jsonl"
    rows = [
        {"id": "easy_1", "code": "A1", "image_path": str(im1), "gt": ann_easy.model_dump(exclude_none=True), "width": 800, "height": 600, "split": "train"},
        {"id": "hard_1", "code": "B15", "image_path": str(im2), "gt": ann_hard.model_dump(exclude_none=True), "width": 1600, "height": 1200, "split": "train"},
        {"id": "empty_1", "code": "B9", "image_path": str(im3), "gt": ann_empty.model_dump(exclude_none=True), "width": 640, "height": 480, "split": "train"},
        {"id": "rule_1", "code": "B1", "image_path": str(im4), "gt": ann_rule.model_dump(exclude_none=True), "width": 800, "height": 600, "split": "train"},
        {"id": "table_1", "code": "A7", "image_path": str(im5), "gt": ann_table.model_dump(exclude_none=True), "width": 900, "height": 500, "split": "train"},
    ]
    manifest.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return OCRDataset.from_manifest_jsonl(manifest)


def test_exact_polygon_iou():
    sq = [Point(x=10, y=10), Point(x=30, y=10), Point(x=30, y=30), Point(x=10, y=30)]
    shifted = [Point(x=20, y=10), Point(x=40, y=10), Point(x=40, y=30), Point(x=20, y=30)]
    assert abs(polygon_iou(sq, sq) - 1.0) < 1e-6
    assert abs(polygon_iou(sq, shifted) - (1.0 / 3.0)) < 1e-4


def test_image_complexity_ordering(tmp_path: Path):
    ds = _make_sample_dataset(tmp_path)
    c_easy = ds.get("A1__easy_1").complexity.score
    c_hard = ds.get("B15__hard_1").complexity.score
    c_empty = ds.get("B9__empty_1").complexity.score
    assert c_hard > c_easy + 0.25, (c_easy, c_hard)
    assert c_empty <= 0.25


def test_all_output_formats_roundtrip_and_perfect_reward(tmp_path: Path):
    ds = _make_sample_dataset(tmp_path)
    sample = ds.get("A1__easy_1")
    gen = TaskGenerator()
    eng = RewardEngine()
    rng = random.Random(7)

    for fmt in ["plain_text", "markdown", "xml_tagged", "json_lines", "json_blocks", "json_dynamic", "json_schema_strict", "json_canonical"]:
        spec = gen.generate(
            sample,
            task_complexity=0.85,
            rng=rng,
            forced_task_type="strict_schema_ocr" if fmt == "json_schema_strict" else ("grounded_ocr" if fmt.startswith("json_") else "full_ocr"),
            forced_format=None if fmt == "json_schema_strict" else fmt,  # type: ignore[arg-type]
        )
        assert spec.target_text is not None
        ann_back, ok, err = parse_prediction_to_annotation(spec.target_text, fmt, img_size=spec.image_size, dynamic_spec=spec.dynamic_spec)  # type: ignore[arg-type]
        assert ok and ann_back is not None, f"Format {fmt} failed parse: {err}"
        rb = eng.score(spec, spec.target_text)
        assert rb.total >= 0.92, f"Format {fmt} low self-reward: {rb.to_dict()}"


def test_vqa_tasks_and_rewards(tmp_path: Path):
    ds = _make_sample_dataset(tmp_path)
    sample = ds.get("A1__easy_1")
    gen = TaskGenerator()
    eng = RewardEngine()
    rng = random.Random(123)

    for vtype in ["vqa_presence", "vqa_count", "vqa_reading_order", "vqa_spatial", "vqa_attribute"]:
        spec = gen.generate(sample, task_complexity=0.15, rng=rng, forced_task_type=vtype)  # type: ignore[arg-type]
        ans = str(spec.target_vqa["answer"])
        rb_ok = eng.score(spec, ans)
        rb_bad = eng.score(spec, "zzzzzz 99999")
        assert rb_ok.total >= 0.95, (vtype, rb_ok.to_dict())
        assert rb_bad.total <= 0.25, (vtype, rb_bad.to_dict())


def test_provenance_grounded_vqa(tmp_path: Path):
    ds = _make_sample_dataset(tmp_path)
    sample = ds.get("A1__easy_1")
    gen = TaskGenerator()
    eng = RewardEngine()
    spec = gen.generate(sample, task_complexity=0.60, rng=random.Random(11), forced_task_type="vqa_grounded")
    assert spec.output_format == "vqa_json" and spec.target_text is not None

    rb_good = eng.score(spec, spec.target_text)
    assert rb_good.total >= 0.95, rb_good.to_dict()

    # Right answer but bogus evidence box -> smooth partial credit (<= 0.50), well below full score
    wrong_box = json.dumps({"answer": spec.target_vqa["answer"], "evidence_box": [800, 800, 990, 990]})
    rb_wrong_box = eng.score(spec, wrong_box)
    assert rb_wrong_box.total <= 0.51, rb_wrong_box.to_dict()

    # Wrong answer but exact box -> smooth partial credit (<= 0.35), well below full score
    wrong_ans = json.dumps({"answer": "ZZZZZZZZ", "evidence_box": spec.target_vqa["evidence_box_norm1000"]})
    rb_wrong_ans = eng.score(spec, wrong_ans)
    assert rb_wrong_ans.total <= 0.36, rb_wrong_ans.to_dict()


def test_numeric_reasoning_and_rule_logic(tmp_path: Path):
    ds = _make_sample_dataset(tmp_path)
    sample = ds.get("B1__rule_1")
    gen = TaskGenerator()
    eng = RewardEngine()

    for seed in range(10):
        sp_num = gen.generate(sample, task_complexity=0.55, rng=random.Random(seed), forced_task_type="vqa_numeric_reasoning")
        assert sp_num.task_type == "vqa_numeric_reasoning"
        ans = str(sp_num.target_vqa["answer"])
        assert eng.score(sp_num, ans).total >= 0.99
        assert eng.score(sp_num, "999999").total == 0.0

        sp_rule = gen.generate(sample, task_complexity=0.55, rng=random.Random(seed + 100), forced_task_type="vqa_rule_logic")
        assert sp_rule.task_type == "vqa_rule_logic"
        r_ans = str(sp_rule.target_vqa["answer"])
        wrong = "no" if r_ans == "yes" else "yes"
        assert eng.score(sp_rule, r_ans).total >= 0.99
        assert eng.score(sp_rule, wrong).total == 0.0


def test_unanswerable_vqa(tmp_path: Path):
    ds = _make_sample_dataset(tmp_path)
    sample = ds.get("A1__easy_1")
    gen = TaskGenerator()
    eng = RewardEngine()

    sp_short = gen.generate(sample, task_complexity=0.20, rng=random.Random(3), forced_task_type="vqa_unanswerable")
    assert sp_short.output_format == "vqa_short"
    assert eng.score(sp_short, "UNANSWERABLE").total == 1.0
    assert eng.score(sp_short, "support@example.com").total == 0.0

    # Test both unanswerable and answerable JSON variants
    found_unans_json = False
    found_ans_json = False
    for s in range(30):
        sp = gen.generate(sample, task_complexity=0.60, rng=random.Random(s), forced_task_type="vqa_unanswerable")
        if sp.output_format == "vqa_json":
            if not sp.target_vqa.get("answerable", False):
                found_unans_json = True
                assert eng.score(sp, '{"answerable": false, "answer": null}').total == 1.0
                assert eng.score(sp, '{"answerable": true, "answer": "hallucinated"}').total == 0.0
            else:
                found_ans_json = True
                assert eng.score(sp, sp.target_text or "").total >= 0.99
                assert eng.score(sp, '{"answerable": false, "answer": null}').total == 0.0
    assert found_unans_json and found_ans_json


def test_unit_test_ocr(tmp_path: Path):
    ds = _make_sample_dataset(tmp_path)
    sample = ds.get("A1__easy_1")
    gen = TaskGenerator()
    eng = RewardEngine()
    sp = gen.generate(sample, task_complexity=0.35, rng=random.Random(5), forced_task_type="unit_test_ocr")
    ut = sp.metadata["unit_tests"]
    assert ut["present"] and ut["absent"]

    rb_ok = eng.score(sp, sp.target_text or "")
    assert rb_ok.total >= 0.95
    assert rb_ok.details["unit_tests_passed"] == rb_ok.details["unit_tests_total"]

    # Inject a decoy from absent list -> drops score
    polluted = (sp.target_text or "") + "\n" + ut["absent"][0]
    rb_polluted = eng.score(sp, polluted)
    assert rb_polluted.details["absent_passed"] < len(ut["absent"])
    assert rb_polluted.total < rb_ok.total


def test_table_cell_relations(tmp_path: Path):
    ds = _make_sample_dataset(tmp_path)
    sample = ds.get("A7__table_1")
    gen = TaskGenerator()
    eng = RewardEngine()

    seen_modes = set()
    for s in range(30):
        sp = gen.generate(sample, task_complexity=0.75, rng=random.Random(s), forced_task_type="table_cell_relation")
        assert sp.task_type == "table_cell_relation"
        if sp.output_format == "vqa_json":
            seen_modes.add("json")
            assert eng.score(sp, sp.target_text or "").total >= 0.99
            assert eng.score(sp, '{"relations": []}').total == 0.0
        else:
            seen_modes.add("vqa_short")
            assert eng.score(sp, str(sp.target_vqa["answer"])).total >= 0.99
            assert eng.score(sp, "WRONG_CELL").total <= 0.25
    assert seen_modes == {"json", "vqa_short"}


def test_ocr_verify_correct(tmp_path: Path):
    ds = _make_sample_dataset(tmp_path)
    sample = ds.get("A1__easy_1")
    gen = TaskGenerator()
    eng = RewardEngine()

    seen_exact = False
    seen_corr = False
    for s in range(30):
        sp = gen.generate(sample, task_complexity=0.65, rng=random.Random(s), forced_task_type="ocr_verify_correct")
        assert sp.target_text is not None
        rb_ok = eng.score(sp, sp.target_text)
        assert rb_ok.total >= 0.98, rb_ok.to_dict()
        if sp.metadata["is_exact"]:
            seen_exact = True
        else:
            seen_corr = True
            # Returning the unedited noisy draft marked as "exact" should score notably lower
            lazy = json.dumps({"status": "exact", "corrected_text": sp.target_vqa["draft_text"]})
            rb_lazy = eng.score(sp, lazy)
            assert rb_lazy.total < 0.70, rb_lazy.to_dict()
    assert seen_exact and seen_corr


def test_orientation_traps_and_flip_tool(tmp_path: Path):
    ds = _make_sample_dataset(tmp_path)
    sample = ds.get("A1__easy_1")
    # 4x rot90 returns to identity
    ann_r = sample.annotation
    for _ in range(4):
        ann_r = transform_annotation(ann_r, "rot90")
    assert polygon_iou(sample.annotation.objects[0].lines[0].polygon, ann_r.objects[0].lines[0].polygon) > 0.999
    # 2x mirror_h returns to identity
    ann_m = transform_annotation(transform_annotation(sample.annotation, "mirror_h"), "mirror_h")
    assert polygon_iou(sample.annotation.objects[0].lines[0].polygon, ann_m.objects[0].lines[0].polygon) > 0.999

    env = MultiTurnOCREnv(ds, max_turns=5, enable_tools=True)
    obs = env.reset(seed=17, sample=sample, task_type="orientation_trap")
    tr = env.current_task.image_transform
    assert tr in ("rot90", "rot180", "rot270", "mirror_h")
    assert obs.metadata["image_transform"] == tr

    # Apply compensating tool
    if tr == "mirror_h":
        r1 = env.step('<tool_call>{"name": "flip_view", "arguments": {"direction": "horizontal"}}</tool_call>')
    else:
        undo = {"rot90": 270, "rot180": 180, "rot270": 90}[tr]
        r1 = env.step(f'<tool_call>{{"name": "rotate_view", "arguments": {{"angle_deg": {undo}}}}}</tool_call>')
    assert not r1.terminated

    r2 = env.step(env.current_task.target_text or "")
    assert r2.terminated and r2.reward >= 0.95
    assert r2.info["reward_breakdown"]["details"]["fixed_orientation"] is True


def test_strict_json_schema_conformance(tmp_path: Path):
    ds = _make_sample_dataset(tmp_path)
    sample = ds.get("A1__easy_1")
    gen = TaskGenerator()
    eng = RewardEngine()
    sp = gen.generate(sample, task_complexity=0.80, rng=random.Random(21), forced_task_type="strict_schema_ocr")
    assert sp.json_schema is not None and sp.target_text is not None

    # Valid target passes strict schema
    assert validate_json_schema(json.loads(sp.target_text), sp.json_schema) == []
    rb_ok = eng.score(sp, sp.target_text)
    assert rb_ok.total >= 0.92 and rb_ok.details["schema_valid"] is True

    # Extra forbidden property fails schema validation and reduces format credit instead of zeroing the episode
    bad_obj = json.loads(sp.target_text)
    bad_obj["unexpected_extra_key"] = 123
    rb_bad = eng.score(sp, json.dumps(bad_obj))
    assert rb_bad.format_reward == 0.35 and rb_bad.details["schema_valid"] is False
    assert rb_bad.total < rb_ok.total and rb_bad.total > 0.50


def test_grounded_tool_reward_and_scratchpad_tools(tmp_path: Path):
    ds = _make_sample_dataset(tmp_path)
    sched = CurriculumScheduler(image_complexity=0.80, task_complexity=0.85, rolling_n=4, target_reward=0.80)
    env = MultiTurnOCREnv(ds, scheduler=sched, max_turns=6, enable_tools=True, auto_curriculum=True)

    obs = env.reset(seed=1, sample=ds.get("B15__hard_1"), task_type="grounded_ocr", output_format="json_canonical")
    assert obs.turn == 0 and obs.image_data_url is not None and len(obs.tools) == 9

    # Turn 1: grounded crop_zoom intersecting GT text (x=12..48, y=10..50 in norm100 -> 120..480, 100..500 in norm1000)
    r1 = env.step('<tool_call>{"name": "crop_zoom", "arguments": {"x0": 100, "y0": 100, "x1": 500, "y1": 500, "scale": 2.0}}</tool_call>')
    assert not r1.terminated and r1.observation is not None

    # Turn 2: visual scratchpad tools (highlight_box, draw_ruler, mask_region)
    r2 = env.step({
        "role": "assistant",
        "tool_calls": [
            {"id": "c1", "function": {"name": "highlight_box", "arguments": json.dumps({"x0": 120, "y0": 100, "x1": 480, "y1": 300, "label": "board"})}},
            {"id": "c2", "function": {"name": "draw_ruler", "arguments": json.dumps({"orientation": "horizontal", "pos": 250})}},
            {"id": "c3", "function": {"name": "mask_region", "arguments": json.dumps({"x0": 700, "y0": 700, "x1": 950, "y1": 950, "mode": "dim"})}},
        ],
    })
    assert not r2.terminated and len(r2.observation.tool_feedback) == 3

    # Turn 3: reset_view
    r3 = env.step('<tool_call>{"name": "reset_view", "arguments": {}}</tool_call>')
    assert not r3.terminated

    # Turn 4: final answer using ground truth
    r4 = env.step(env.current_task.target_text or "")
    assert r4.terminated and not r4.truncated
    assert r4.reward >= 0.90, r4.info
    assert r4.info["reward_breakdown"]["details"]["grounded_hits"] >= 2

    # Anti-placebo test: grounded crop followed by WRONG answer must earn 0 positive tool credit
    env.reset(seed=2, sample=ds.get("B15__hard_1"), task_type="grounded_ocr", output_format="json_canonical")
    env.step('<tool_call>{"name": "crop_zoom", "arguments": {"x0": 100, "y0": 100, "x1": 500, "y1": 500}}</tool_call>')
    r_wrong = env.step('{"objects": [], "no_text": true}')
    assert r_wrong.info["reward_breakdown"]["details"]["tool_credit_gated"] == 0.0


def test_rl_hygiene_and_prompt_variety(tmp_path: Path):
    # Repetition loop detector
    loop_txt = ("Revenue grew 24% year over year. " * 20).strip()
    is_loop, pen = detect_repetition_loop(loop_txt)
    assert is_loop and pen >= 0.10
    assert detect_repetition_loop("Short clean text.") == (False, 0.0)

    # Observation loss masking
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": [{"type": "text", "text": "read this"}, {"type": "image_url", "image_url": {"url": "data:..."}}]},
        {"role": "assistant", "content": '<tool_call>{"name": "crop_zoom", "arguments": {"x0": 0, "y0": 0, "x1": 500, "y1": 500}}</tool_call>'},
        {"role": "tool", "tool_call_id": "1", "content": "Cropped"},
        {"role": "user", "content": [{"type": "text", "text": "next"}, {"type": "image_url", "image_url": {"url": "data:..."}}]},
        {"role": "assistant", "content": "FINAL ANSWER"},
    ]

    class _DummyTok:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [ord(c) for c in text]

    plan = build_turn_loss_masks(msgs, tokenizer=_DummyTok())
    assert plan["trainable_turns"] == 2
    assert plan["masked_observation_turns"] == 4
    assert len(plan["input_ids"]) == len(plan["loss_mask"])
    assert sum(plan["loss_mask"]) > 0 and 0 in plan["loss_mask"]

    # Over-turn trajectory masking
    hyg_trunc = compute_trajectory_hygiene({"truncated": True, "reward": 0.0, "turns": 5, "info": {"tool_calls_used": 5}}, mask_overturn=True)
    assert hyg_trunc["train_mask"] == 0.0 and hyg_trunc["overturn_truncated"] is True
    hyg_ok = compute_trajectory_hygiene({"truncated": False, "reward": 0.9, "turns": 2, "info": {"tool_calls_used": 1}}, mask_overturn=True)
    assert hyg_ok["train_mask"] == 1.0

    # Prompt variety across seeds
    ds = _make_sample_dataset(tmp_path)
    sample = ds.get("A1__easy_1")
    gen = TaskGenerator()
    prompts = {gen.generate(sample, task_complexity=0.30, rng=random.Random(s), forced_task_type="full_ocr", forced_format="plain_text").prompt for s in range(25)}
    assert len(prompts) >= 4, f"Expected diverse prompts, got {len(prompts)}"


def test_frozen_eval_manifest_and_trl_adapter(tmp_path: Path):
    ds = _make_sample_dataset(tmp_path)
    mp = tmp_path / "eval.jsonl"
    specs = build_eval_manifest(ds, mp, n_tasks=20, seed=99)
    loaded = load_eval_manifest(mp)
    assert len(loaded) == 20
    assert loaded[0].task_id == specs[0].task_id

    reward_fn = make_trl_reward_fn()
    completions = [sp.target_text or str((sp.target_vqa or {}).get("answer", "")) for sp in loaded]
    rewards = reward_fn(completions, [sp.to_manifest_dict() for sp in loaded])
    assert all(r >= 0.90 for r in rewards), rewards


def test_tinker_adapter_end_to_end(tmp_path: Path):
    import asyncio
    import pickle

    from veriread.adapters import OCREnvGroupBuilder, OCRMessageEnv, OCRRLDatasetBuilder

    ds = _make_sample_dataset(tmp_path)
    eval_mp = tmp_path / "eval_tinker.jsonl"
    build_eval_manifest(ds, eval_mp, n_tasks=6, seed=7)

    # 1. OCRRLDatasetBuilder produces shuffled training batches + optional frozen eval dataset
    builder = OCRRLDatasetBuilder(
        dataset_root=str(tmp_path / "manifest.jsonl"),
        is_manifest_jsonl=True,
        eval_manifest_path=str(eval_mp),
        batch_size=4,
        group_size=3,
        num_batches=5,
        seed=42,
        image_complexity_start=0.20,
        image_complexity_end=0.80,
        task_complexity_start=0.25,
        task_complexity_end=0.85,
    )
    train_rl, test_rl = asyncio.run(builder())
    assert len(train_rl) == 5
    assert test_rl is not None and len(test_rl) == 1

    batch0 = train_rl.get_batch(0)
    batch_last = train_rl.get_batch(4)
    assert len(batch0) == 4
    # Verify soft curriculum progresses smoothly in expectation from batch 0 -> last batch
    mean_tc0 = sum(b.task_manifest_dict["task_complexity"] for b in batch0) / len(batch0)
    mean_tc_last = sum(b.task_manifest_dict["task_complexity"] for b in batch_last) / len(batch_last)
    assert mean_tc_last > mean_tc0

    # 2. OCREnvGroupBuilder must be pickle-safe for Tinker's distributed rollout workers
    gb: OCREnvGroupBuilder = batch0[0]
    restored: OCREnvGroupBuilder = pickle.loads(pickle.dumps(gb))
    assert restored.logging_tags() == gb.logging_tags()
    assert len(restored.logging_tags()) == 4
    assert any(t.startswith("effort:") for t in restored.logging_tags())
    envs = asyncio.run(restored.make_envs(renderer=None))
    assert len(envs) == 3

    # 3. OCRMessageEnv multi-turn tool call returning PIL ImagePart + grounded tool reward
    hard_sample = ds.get("B15__hard_1")
    spec = TaskGenerator().generate(
        hard_sample, task_complexity=0.85, rng=random.Random(1),
        forced_task_type="grounded_ocr", forced_format="json_canonical",
    )
    msg_env = OCRMessageEnv(task=spec, max_turns=5, enable_tools=True)
    init_msgs = asyncio.run(msg_env.initial_observation())
    assert len(init_msgs) == 2
    assert init_msgs[1]["content"][0]["type"] == "image"
    assert isinstance(init_msgs[1]["content"][0]["image"], Image.Image)

    # Turn 1: native Tinker/OpenAI tool_calls dict
    s1 = asyncio.run(msg_env.step({
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"id": "call_1", "function": {"name": "crop_zoom", "arguments": json.dumps({"x0": 100, "y0": 100, "x1": 500, "y1": 500})}},
        ],
    }))
    assert not s1.episode_done and s1.reward == 0.0
    assert s1.next_messages[-1]["role"] == "tool"
    assert s1.next_messages[-1]["content"][1]["type"] == "image"
    assert isinstance(s1.next_messages[-1]["content"][1]["image"], Image.Image)

    # Turn 2: final answer
    s2 = asyncio.run(msg_env.step({"role": "assistant", "content": spec.target_text or ""}))
    assert s2.episode_done and s2.reward >= 0.95
    assert s2.metrics["episode/grounded_tool_hits"] == 1.0
    assert s2.metrics["reward/tool_bonus"] == 0.0
    assert s2.metrics["episode/single_turn"] == 0.0


def test_single_turn_tasks(tmp_path: Path):
    import asyncio
    from veriread.adapters.tinker_adapter import OCRMessageEnv, OCRRLDataset

    ds = _make_sample_dataset(tmp_path)
    sample = ds.get("A1__easy_1")
    gen = TaskGenerator()

    # Single-turn generation should stamp metadata, exclude orientation_trap, and include markdown full_ocr
    seen_types = set()
    seen_fmts = set()
    for s in range(40):
        sp = gen.generate(sample, task_complexity=0.75, rng=random.Random(s), single_turn=True)
        assert sp.metadata.get("single_turn") is True
        assert sp.task_type != "orientation_trap"
        seen_types.add(sp.task_type)
        if sp.task_type == "full_ocr":
            seen_fmts.add(sp.output_format)
    assert "full_ocr" in seen_types
    assert "markdown" in seen_fmts

    # OCRRLDataset should mix single-turn (enable_tools=False, max_turns=1) and multi-turn builders
    rl_ds = OCRRLDataset(dataset=ds, batch_size=20, group_size=2, num_batches=5, seed=7, single_turn_prob=0.5)
    batch = rl_ds.get_batch(0)
    st_builders = [b for b in batch if not b.enable_tools]
    mt_builders = [b for b in batch if b.enable_tools]
    assert len(st_builders) > 0 and len(mt_builders) > 0
    for b in st_builders:
        assert b.max_turns == 1 and b.max_tool_calls == 0

    # Single-turn OCRMessageEnv completes on Turn 1 with tool_bonus == 0 and episode/single_turn == 1.0
    st_spec = gen.generate(sample, task_complexity=0.65, rng=random.Random(3), forced_task_type="full_ocr", forced_format="markdown", single_turn=True)
    env = OCRMessageEnv(task=st_spec, max_turns=1, enable_tools=False)
    init = asyncio.run(env.initial_observation())
    assert "tool" not in init[0]["content"].lower()
    res = asyncio.run(env.step({"role": "assistant", "content": st_spec.target_text or ""}))
    assert res.episode_done and res.reward >= 0.95
    assert res.metrics["episode/single_turn"] == 1.0
    assert res.metrics["reward/tool_bonus"] == 0.0
    assert res.metrics["episode/turns_used"] == 1.0


def test_reward_shaping_and_low_var_group_suppression(tmp_path: Path):
    import asyncio
    from types import SimpleNamespace
    from veriread.adapters.tinker_adapter import (
        OCREnvGroupBuilder,
        OCRMessageEnv,
        shape_training_reward,
    )

    # Smooth convex sharpening (no discontinuous cliffs) matches Fireworks adapter
    assert shape_training_reward(0.50, scale=2.0) == 0.75
    assert shape_training_reward(0.85, scale=2.0) > shape_training_reward(0.75, scale=2.0) + 0.25
    assert shape_training_reward(1.00, scale=2.0) == 2.0

    # OCRMessageEnv preserves raw reward/total while returning shaped reward when enabled
    ds = _make_sample_dataset(tmp_path)
    sample = ds.get("A1__easy_1")
    spec = TaskGenerator().generate(
        sample, task_complexity=0.5, rng=random.Random(1),
        forced_task_type="full_ocr", forced_format="plain_text", single_turn=True,
    )
    env = OCRMessageEnv(task=spec, max_turns=1, enable_tools=False, shape_reward=True, reward_scale=2.0)
    asyncio.run(env.initial_observation())
    res = asyncio.run(env.step({"role": "assistant", "content": spec.target_text or ""}))
    assert res.metrics["reward/total"] >= 0.99
    assert res.metrics["reward/base_total"] >= 0.99
    assert res.reward >= 1.98 and res.metrics["reward/shaped"] == res.reward

    # Low-variance group suppression flattens dead groups to exact constant mean
    gb = OCREnvGroupBuilder(task_manifest_dict=spec.to_manifest_dict(), min_group_reward_std=0.05)
    dead_trajs = [SimpleNamespace(transitions=[SimpleNamespace(reward=r)]) for r in [0.68, 0.69, 0.68, 0.69]]
    deltas_dead = asyncio.run(gb.compute_group_rewards(dead_trajs, []))
    totals_dead = [r + d[0] for r, d in zip([0.68, 0.69, 0.68, 0.69], deltas_dead)]
    assert max(totals_dead) - min(totals_dead) < 1e-9
    assert all(d[1]["episode/low_var_suppressed"] == 1.0 for d in deltas_dead)

    # Healthy mixed group is untouched
    mixed_trajs = [SimpleNamespace(transitions=[SimpleNamespace(reward=r)]) for r in [0.5, 1.5, 2.5, 3.0]]
    deltas_mixed = asyncio.run(gb.compute_group_rewards(mixed_trajs, []))
    assert all(d[0] == 0.0 and d[1]["episode/low_var_suppressed"] == 0.0 for d in deltas_mixed)


def test_unambiguous_vqa_and_schema_numeric_softening(tmp_path: Path):
    ds = _make_sample_dataset(tmp_path)
    gen = TaskGenerator()
    eng = RewardEngine()

    # 1. vqa_reading_order must skip wild B* scenes (fallback to spot_text/region_ocr)
    wild = ds.get("B15__hard_1")
    sp_wild_ro = gen.generate(wild, task_complexity=0.45, rng=random.Random(7), forced_task_type="vqa_reading_order")
    assert sp_wild_ro.task_type != "vqa_reading_order"

    # 2. vqa_grounded on wild B* scenes must never ask reading-order "first readable line"
    for s in range(25):
        sp_g = gen.generate(wild, task_complexity=0.60, rng=random.Random(s), forced_task_type="vqa_grounded")
        assert sp_g.task_type == "vqa_grounded"
        assert "reading order" not in sp_g.prompt.lower()
        rb_g = eng.score(sp_g, sp_g.target_text or "")
        assert rb_g.total >= 0.95, rb_g.to_dict()

    # 3. strict_schema_ocr gives partial credit (format_reward=0.70) on minor numeric-bound overflow
    doc = ds.get("A1__easy_1")
    sp_s = None
    for s in range(30):
        cand = gen.generate(doc, task_complexity=0.80, rng=random.Random(s), forced_task_type="strict_schema_ocr")
        if cand.dynamic_spec and cand.dynamic_spec.box_key:
            sp_s = cand
            break
    assert sp_s is not None and sp_s.target_text is not None
    obj = json.loads(sp_s.target_text)
    root_key = sp_s.dynamic_spec.root_key
    box_key = sp_s.dynamic_spec.box_key
    items_list = obj[root_key] if root_key else obj
    box_val = items_list[0][box_key]
    overflow = 100005  # strictly above maximum in any coord_mode (100, 1000, or pixels)
    if isinstance(box_val[0], list):
        box_val[0][0] = overflow
    else:
        box_val[2] = overflow
    rb_bound = eng.score(sp_s, json.dumps(obj))
    assert rb_bound.format_reward == 0.70 and rb_bound.total >= 0.70, rb_bound.to_dict()
    assert rb_bound.details["schema_valid"] is False and rb_bound.details.get("schema_errors")

    # 4. OCRDataset.filter_max_lines filters dense samples cleanly
    small_ds = ds.filter_max_lines(2)
    assert len(small_ds) < len(ds)
    assert all(len(s.annotation.all_lines(include_illegible_empty=False)) <= 2 for s in small_ds.samples)


def test_second_round_audit_invariants(tmp_path: Path):
    import time
    from veriread.tasks import _NEGATIVE_DECOYS
    from veriread.tools import ToolCall, VisualToolExecutor

    ds = _make_sample_dataset(tmp_path)
    gen = TaskGenerator()
    eng = RewardEngine()

    # 1. vqa_rule_logic: time_range must not leak raw schedule, prohibition must balance yes/no
    rule_s = ds.get("B1__rule_1")
    prohib_ans = []
    for i in range(80):
        sp = gen.generate(rule_s, task_complexity=0.55, rng=random.Random(i), forced_task_type="vqa_rule_logic")
        rk = sp.metadata.get("rule_kind")
        if rk == "time_range":
            assert sp.metadata["raw_rule"] not in sp.prompt
        elif rk == "prohibition":
            prohib_ans.append(sp.target_vqa["answer"])
    assert "yes" in prohib_ans and "no" in prohib_ans

    # 2. vqa_unanswerable: matched question templates appear for BOTH answerable & unanswerable
    doc_s = ds.get("A1__easy_1")
    ans_has_line_q = unans_has_line_q = False
    for i in range(80):
        sp = gen.generate(doc_s, task_complexity=0.60, rng=random.Random(i), forced_task_type="vqa_unanswerable")
        is_ans = (sp.target_vqa.get("kind") == "text") or (sp.target_vqa.get("answerable") is True)
        if "full text line containing" in sp.prompt:
            if is_ans:
                ans_has_line_q = True
            else:
                unans_has_line_q = True
    assert ans_has_line_q and unans_has_line_q

    # 3. spot_text negatives must not come verbatim from fixed _NEGATIVE_DECOYS
    neg_seen = 0
    for i in range(100):
        sp = gen.generate(doc_s, task_complexity=0.80, rng=random.Random(i), forced_task_type="spot_text")
        if sp.metadata.get("is_negative"):
            neg_seen += 1
            assert sp.metadata["query_text"] not in _NEGATIVE_DECOYS
    assert neg_seen > 0

    # 4. orientation_trap diagnose mode includes "normal"
    oris = set()
    for i in range(80):
        sp = gen.generate(doc_s, task_complexity=0.70, rng=random.Random(i), forced_task_type="orientation_trap")
        if sp.output_format == "vqa_json":
            oris.add(sp.target_vqa["orientation"])
    assert "normal" in oris and "rot90" in oris

    # 5. Markdown preserves real GT bullets (• and *) and scores 1.0 on gold
    img_p = tmp_path / "md_bullet.png"
    Image.new("RGB", (800, 600), (255, 255, 255)).save(img_p)
    b_ann = OCRAnnotation(objects=[
        Text(type="list_item", lines=[
            TextLine(text="• Bullet item one", polygon=[Point(x=10, y=10), Point(x=80, y=10), Point(x=80, y=12), Point(x=10, y=12)]),
            TextLine(text="plain item two", polygon=[Point(x=10, y=14), Point(x=80, y=14), Point(x=80, y=16), Point(x=10, y=16)]),
        ])
    ])
    from veriread.dataset import OCRSample
    from veriread.difficulty import score_image_complexity
    b_s = OCRSample("A1__md", "A1", img_p, b_ann, {"id": "md", "code": "A1", "width": 800, "height": 600}, score_image_complexity(b_ann, code="A1"))
    sp_md = gen.generate(b_s, task_complexity=0.5, rng=random.Random(0), forced_task_type="full_ocr", forced_format="markdown")
    assert eng.score(sp_md, sp_md.target_text or "").total >= 0.999

    # 6. High-res scanline mask_iou does not collapse on thin single-line quantization
    thin_ann = OCRAnnotation(objects=[
        Text(lines=[TextLine(text="Thin line", polygon=[Point(x=15.109, y=36.966), Point(x=88.18, y=36.966), Point(x=88.18, y=38.71), Point(x=15.109, y=38.71)])])
    ])
    thin_s = OCRSample("A24__thin", "A24", img_p, thin_ann, {"id": "thin", "code": "A24", "width": 800, "height": 600}, score_image_complexity(thin_ann, code="A24"))
    sp_thin = gen.generate(thin_s, task_complexity=0.5, rng=random.Random(0), forced_task_type="spot_text")
    rb_thin = eng.score(sp_thin, sp_thin.target_text or "")
    assert rb_thin.details["mask_iou"] >= 0.99 and rb_thin.total >= 0.98

    # 7. NaN / Inf tool coordinates and angles are rejected with ok=False
    ex = VisualToolExecutor(img_p)
    assert not ex.execute(ToolCall("crop_zoom", {"x0": float("nan"), "y0": 0, "x1": 100, "y1": 100}), encode_data_url=False).ok
    assert not ex.execute(ToolCall("draw_ruler", {"orientation": "horizontal", "pos": float("inf")}), encode_data_url=False).ok
    assert not ex.execute(ToolCall("rotate_view", {"angle_deg": float("nan")}), encode_data_url=False).ok

    # 8. Group-safe exclusion drops sibling pages sharing group_id with excluded test sample_id
    mirror = tmp_path / "mirror"
    (mirror / "data" / "A1").mkdir(parents=True)
    Image.new("RGB", (400, 400), (255, 255, 255)).save(mirror / "data" / "A1" / "p1.png")
    Image.new("RGB", (400, 400), (255, 255, 255)).save(mirror / "data" / "A1" / "p2.png")
    Image.new("RGB", (400, 400), (255, 255, 255)).save(mirror / "data" / "A1" / "other.png")
    simple_gt = {"objects": [{"lines": [{"text": "Hello", "polygon": [{"x": 10, "y": 10}, {"x": 50, "y": 10}, {"x": 50, "y": 20}, {"x": 10, "y": 20}]}]}]}
    (mirror / "data" / "A1" / "metadata.jsonl").write_text("\n".join([
        json.dumps({"id": "doc1_p1", "file_name": "p1.png", "group_id": "doc1", "gt": simple_gt}),
        json.dumps({"id": "doc1_p2", "file_name": "p2.png", "group_id": "doc1", "gt": simple_gt}),
        json.dumps({"id": "doc2_p1", "file_name": "other.png", "group_id": "doc2", "gt": simple_gt}),
    ]) + "\n", encoding="utf-8")
    loaded = OCRDataset.from_hf_local_mirror(mirror, exclude_sample_ids={"A1__doc1_p1"})
    assert [s.sample_id for s in loaded.samples] == ["A1__doc2_p1"]

    # 9. Dense 150-line page scores in < 1.0s
    dense_objs = [
        Text(lines=[TextLine(text=f"Row {i:03d}: sample financial ledger entry number {i * 19}", polygon=[Point(x=5, y=0.5 + 0.6 * i), Point(x=90, y=0.5 + 0.6 * i), Point(x=90, y=1.0 + 0.6 * i), Point(x=5, y=1.0 + 0.6 * i)])])
        for i in range(150)
    ]
    dense_ann = OCRAnnotation(objects=dense_objs)
    dense_s = OCRSample("A16__dense", "A16", img_p, dense_ann, {"id": "dense", "code": "A16", "width": 1200, "height": 1600}, score_image_complexity(dense_ann, code="A16"))
    sp_dense = gen.generate(dense_s, task_complexity=0.80, rng=random.Random(0), forced_task_type="grounded_ocr", forced_format="json_canonical")
    t0 = time.time()
    rb_dense = eng.score(sp_dense, sp_dense.target_text or "")
    assert (time.time() - t0) < 1.0 and rb_dense.total >= 0.999


def test_prompt_diversity_holdout_and_real_negatives(tmp_path: Path):
    """Verify pick_prompt brace unescaping, train/eval prompt holdout, format diversity, and real cross-image negatives."""
    import re
    from veriread import prompts, score_image_complexity
    from veriread.dataset import OCRDataset, OCRSample
    from veriread.tasks import NegativeLinePool

    img_p = tmp_path / "dummy.png"
    Image.new("RGB", (800, 600), (255, 255, 255)).save(img_p)

    # 1. pick_prompt always formats escaped braces even with zero kwargs (fixes literal {{ }} bug)
    for seed in range(25):
        out_ori = prompts.pick_prompt(prompts.ORIENTATION_TRAP_DIAGNOSE_PROMPTS, random.Random(seed))
        out_tbl = prompts.pick_prompt(prompts.TABLE_RELATIONS_JSON_PROMPTS, random.Random(seed))
        assert "{{" not in out_ori and "}}" not in out_ori and '{"orientation":' in out_ori
        assert "{{" not in out_tbl and "}}" not in out_tbl and '{"relations":' in out_tbl

    # 2. Every major prompt family has >= 20 train phrasings and strict 0% train/eval overlap
    major_families = [
        prompts.FULL_OCR_PROMPTS,
        prompts.GROUNDED_OCR_PROMPTS,
        prompts.VQA_GROUNDED_PROMPTS,
        prompts.STRICT_SCHEMA_PROMPTS,
        prompts.ORIENTATION_TRAP_DIAGNOSE_PROMPTS,
        prompts.ORIENTATION_TRAP_OCR_PROMPTS,
        prompts.SPOT_TEXT_PROMPTS,
        prompts.UNIT_TEST_OCR_PROMPTS,
        prompts.OCR_VERIFY_CORRECT_PROMPTS,
        prompts.REGION_OCR_PROMPTS,
        prompts.FILTERED_OCR_PROMPTS,
        prompts.VQA_PRESENCE_PROMPTS,
    ]
    for fam in major_families:
        tr = prompts.select_prompt_pool(fam, "train")
        ev = prompts.select_prompt_pool(fam, "eval")
        assert len(tr) >= 20, f"Expected >=20 train phrasings, got {len(tr)}"
        assert len(ev) >= 2, f"Expected >=2 eval holdout phrasings, got {len(ev)}"
        assert set(tr).isdisjoint(set(ev))

    # 3. Format instructions vary in training AND hold out eval-only phrasings with 0% overlap
    for fmt_fam in [
        prompts.FORMAT_PLAIN_TEXT_PROMPTS,
        prompts.FORMAT_MARKDOWN_PROMPTS,
        prompts.FORMAT_XML_PROMPTS,
        prompts.FORMAT_JSON_LINES_PROMPTS,
        prompts.FORMAT_JSON_BLOCKS_PROMPTS,
        prompts.FORMAT_JSON_CANONICAL_PROMPTS,
        prompts.FORMAT_DYNAMIC_JSON_WRAPPERS,
    ]:
        tr = prompts.select_prompt_pool(fmt_fam, "train")
        ev = prompts.select_prompt_pool(fmt_fam, "eval")
        assert len(tr) >= 8 and len(ev) >= 2 and set(tr).isdisjoint(set(ev))

    # 4. End-to-end TaskGenerator train vs eval produces 0% opening/format overlap and 0 literal {{ }}
    def _mk_sample(sid: str, code: str, lang: str, texts: list[str]) -> OCRSample:
        objs = [
            Text(
                type="paragraph",
                language=lang,
                script="Latn",
                lines=[
                    TextLine(
                        text=t,
                        polygon=[
                            Point(x=10, y=10 + 8 * i),
                            Point(x=85, y=10 + 8 * i),
                            Point(x=85, y=15 + 8 * i),
                            Point(x=10, y=15 + 8 * i),
                        ],
                    )
                    for i, t in enumerate(texts)
                ],
            )
        ]
        ann = OCRAnnotation(objects=objs)
        return OCRSample(
            sample_id=sid,
            code=code,
            image_path=img_p,
            annotation=ann,
            meta={"id": sid, "code": code, "width": 800, "height": 600},
            complexity=score_image_complexity(ann, code=code),
        )

    corpus = [
        _mk_sample("A1__en1", "A1", "en", ["Annual Financial Summary", "Revenue grew twelve percent", "Board approved budget"]),
        _mk_sample("A1__en2", "A1", "en", ["Quarterly Audit Report", "Operating expenses declined", "Shareholder meeting scheduled"]),
        _mk_sample("A1__en3", "A1", "en", ["Employee Handbook Edition", "Standard safety procedures", "Regional branch directory"]),
        _mk_sample("A1__de1", "A1", "de", ["Jahresbericht Vorstand", "Umsatz steigt deutlich", "Prüfung abgeschlossen"]),
        _mk_sample("A1__de2", "A1", "de", ["Kundenservice Abteilung", "Lieferung innerhalb Tagen", "Vertrag gültig sofort"]),
    ]
    ds = OCRDataset(corpus)
    train_gen = TaskGenerator(dataset=ds, prompt_split="train")
    eval_gen = TaskGenerator(dataset=ds, prompt_split="eval")

    train_openings: set[str] = set()
    eval_openings: set[str] = set()
    for i in range(120):
        sp_tr = train_gen.generate(corpus[0], 0.75, random.Random(i), forced_task_type="full_ocr", forced_format="markdown")
        sp_ev = eval_gen.generate(corpus[0], 0.75, random.Random(i), forced_task_type="full_ocr", forced_format="markdown")
        assert "{{" not in sp_tr.prompt and "}}" not in sp_tr.prompt
        assert "{{" not in sp_ev.prompt and "}}" not in sp_ev.prompt
        train_openings.add(sp_tr.prompt.splitlines()[0])
        eval_openings.add(sp_ev.prompt.splitlines()[0])
    assert train_openings.isdisjoint(eval_openings)
    assert len(train_openings) >= 15

    # 5. Cross-image NegativeLinePool produces real same-(code, lang) lines/tokens (never misspelled!)
    en_other_lines = {
        ln.text.strip()
        for s in corpus[1:3]
        for _, _, ln in s.annotation.all_lines()
    }
    en_other_tokens = {
        w
        for txt in en_other_lines
        for w in re.findall(r"[^\s,.;:!?()\[\]\"']+", txt)
        if len(w) >= 4
    }
    en1_text_low = "\n".join(ln.text for _, _, ln in corpus[0].annotation.all_lines()).lower()

    pres_negs = 0
    spot_negs = 0
    unans_line_negs = 0
    for i in range(200):
        sp_p = train_gen.generate(corpus[0], 0.25, random.Random(i), forced_task_type="vqa_presence")
        if sp_p.target_vqa and sp_p.target_vqa["answer"] == "no":
            q = re.search(r'"(.+?)"', sp_p.prompt).group(1)
            assert q in en_other_lines and q.lower() not in en1_text_low
            pres_negs += 1

        sp_s = train_gen.generate(corpus[0], 0.80, random.Random(i), forced_task_type="spot_text")
        if sp_s.metadata.get("is_negative"):
            q = sp_s.metadata["query_text"]
            assert q in en_other_lines and q.lower() not in en1_text_low
            spot_negs += 1

        sp_u = train_gen.generate(corpus[0], 0.30, random.Random(i), forced_task_type="vqa_unanswerable")
        if sp_u.target_vqa and sp_u.target_vqa.get("answer") == "UNANSWERABLE":
            m = re.search(r'"([^"]+)"', sp_u.prompt)
            if m and m.group(1) != "UNANSWERABLE":
                assert m.group(1) in en_other_tokens and m.group(1).lower() not in en1_text_low
                unans_line_negs += 1

    assert pres_negs >= 20 and spot_negs >= 10 and unans_line_negs >= 10







def test_adaptive_task_sampler_rebalancing(tmp_path):
    """AdaptiveTaskSampler upweights low-scoring task types & complexity buckets and caches slots."""
    from veriread.adapters.fireworks_adapter import (
        AdaptiveTaskSampler,
        build_veriread_train_slots,
        complexity_bucket,
    )

    ds = _make_sample_dataset(tmp_path)
    sampler = AdaptiveTaskSampler(ds, num_rows=200, single_turn_prob=0.0)

    # Simulate an eval where hard/grounded tasks score low and low/vqa tasks are near ceiling
    metrics = sampler.update_from_eval(
        task_scores={
            "grounded_ocr": [0.20] * 10,
            "strict_schema_ocr": [0.30] * 10,
            "full_ocr": [0.80] * 10,
            "vqa_unanswerable": [1.00] * 10,
            "vqa_presence": [0.98] * 10,
        },
        complexity_scores={
            "low": [0.95] * 15,
            "mid": [0.75] * 15,
            "high": [0.45] * 15,
            "hard": [0.25] * 15,
        },
    )
    assert sampler.task_type_weights["grounded_ocr"] > sampler.task_type_weights["full_ocr"]
    assert sampler.task_type_weights["grounded_ocr"] > sampler.task_type_weights["vqa_unanswerable"]
    assert sampler.task_type_weights["vqa_unanswerable"] >= sampler.min_weight
    assert sampler.complexity_probs["hard"] > sampler.complexity_probs["high"] > sampler.complexity_probs["low"]
    assert abs(sum(sampler.complexity_probs.values()) - 1.0) < 1e-6
    assert "rebalance/task_weight/grounded_ocr" in metrics
    assert "rebalance/complexity_prob/hard" in metrics

    # Slot caching: repeated resolves of the same slot return the exact same TaskSpec (GRPO group parity)
    slots = build_veriread_train_slots(num_rows=100, seed=7)
    t1, en1 = sampler.resolve_row(slots[0])
    t2, en2 = sampler.resolve_row(slots[0])
    assert t1 is t2 and en1 == en2

    # Empirical check: hard+high buckets dominate over low bucket after rebalancing
    buckets = [complexity_bucket(sampler.resolve_row(s)[0].task_complexity) for s in slots]
    assert buckets.count("hard") + buckets.count("high") > buckets.count("low") * 3


def test_json_pixels_format_and_resize_sync(tmp_path: Path):
    """Inkling 2 native json_pixels format renders, parses, scores 1.0, holds out eval phrasings, and syncs on resize."""
    from veriread.tasks import sync_task_pixel_size

    ds = _make_sample_dataset(tmp_path)
    sample = ds.get("B15__hard_1")
    gen = TaskGenerator()

    # 1. Forced json_pixels generation + perfect target round-trip -> score ~1.0
    spec = gen.generate(
        sample,
        task_complexity=0.85,
        rng=random.Random(11),
        forced_task_type="grounded_ocr",
        forced_format="json_pixels",
        prompt_split="train",
    )
    assert spec.output_format == "json_pixels"
    assert spec.image_size is not None
    w0, h0 = spec.image_size
    assert f"{w0}x{h0}" in spec.prompt
    assert spec.target_text is not None
    parsed = json.loads(spec.target_text)
    assert "items" in parsed and len(parsed["items"]) >= 1
    assert "bbox" in parsed["items"][0] and len(parsed["items"][0]["bbox"]) == 4

    rb = RewardEngine().score(spec, spec.target_text)
    assert rb.total >= 0.98, rb.to_dict()
    assert rb.geometry_reward >= 0.95, rb.to_dict()

    # 2. Eval-only holdout phrasings are disjoint from train phrasings
    train_prompts = {
        gen.generate(sample, 0.85, random.Random(s), forced_task_type="grounded_ocr", forced_format="json_pixels", prompt_split="train").prompt
        for s in range(40)
    }
    eval_prompts = {
        gen.generate(sample, 0.85, random.Random(s), forced_task_type="grounded_ocr", forced_format="json_pixels", prompt_split="eval").prompt
        for s in range(20)
    }
    assert train_prompts.isdisjoint(eval_prompts)

    # 3. sync_task_pixel_size updates prompt dimensions & image_size when resized (e.g. -> 1067x1600)
    synced = sync_task_pixel_size(spec, (1067, 1600))
    assert synced.image_size == (1067, 1600)
    assert "1067x1600" in synced.prompt
    assert f"{w0}x{h0}" not in synced.prompt
    # Rendering target at the synced size must score ~1.0 against the synced task
    synced_target = render_target(sample.annotation, "json_pixels", (1067, 1600))
    rb_sync = RewardEngine().score(synced, synced_target)
    assert rb_sync.total >= 0.98, rb_sync.to_dict()

    # 4. Natural training sampling includes json_pixels in grounded_ocr
    fmts = {
        gen.generate(sample, 0.85, random.Random(s), forced_task_type="grounded_ocr").output_format
        for s in range(30)
    }
    assert "json_pixels" in fmts


def test_multiline_spot_text_and_tight_grounding_reward(tmp_path: Path):
    """spot_text generates multi-line phrase union boxes + pixel/norm1000 variety and weights IoU strongly."""
    ds = _make_sample_dataset(tmp_path)
    sample = ds.get("A1__easy_1")
    gen = TaskGenerator()

    specs = [gen.generate(sample, 0.70, random.Random(s), forced_task_type="spot_text") for s in range(40)]
    multiline_specs = [sp for sp in specs if sp.metadata.get("is_multiline_phrase")]
    scales = {sp.dynamic_spec.coord_scale for sp in specs if sp.dynamic_spec}
    assert len(multiline_specs) >= 3, "Expected multi-line phrase grounding tasks"
    assert scales == {"norm1000", "pixel"}, f"Expected both norm1000 and pixel in spot_text, got {scales}"

    # Verify perfect multi-line target scores ~1.0, while right text + terrible box gets low reward (65% geom weight)
    sp = multiline_specs[0]
    eng = RewardEngine()
    rb_good = eng.score(sp, sp.target_text or "")
    assert rb_good.total >= 0.98, rb_good.to_dict()

    bad_pred = json.dumps({"matches": [{"text": sp.metadata["query_text"], "bbox": [0, 0, 10, 10]}]})
    rb_bad = eng.score(sp, bad_pred)
    assert rb_bad.total <= 0.45, f"Expected low reward for bad box even with exact text, got {rb_bad.to_dict()}"


def test_openenv_adapter_end_to_end(tmp_path: Path):
    """VeriReadOpenEnv supports reset(), multi-turn string & structured tool calls, reward scoring, and client parsing."""
    from veriread.adapters import (
        VeriReadAction,
        VeriReadObservation,
        VeriReadOpenEnv,
        VeriReadOpenEnvClient,
    )

    ds = _make_sample_dataset(tmp_path)
    sample = ds.get("A1__easy_1")
    spec = TaskGenerator(dataset=ds).generate(
        sample,
        task_complexity=0.80,
        rng=random.Random(7),
        forced_task_type="grounded_ocr",
        forced_format="json_pixels",
    )

    env = VeriReadOpenEnv(dataset=ds, max_turns=4, enable_tools=True)
    obs0 = env.reset(episode_id="ep-openenv-1", task_spec=spec)
    assert isinstance(obs0, VeriReadObservation)
    assert obs0.done is False
    assert obs0.reward is None
    assert obs0.turn == 0
    assert obs0.task_id == spec.task_id
    assert obs0.task_type == "grounded_ocr"
    assert obs0.output_format == "json_pixels"
    assert obs0.image_data_url and obs0.image_data_url.startswith("data:image/")
    assert len(obs0.tools) >= 4
    assert env.state.episode_id == "ep-openenv-1"
    assert env.state.step_count == 0
    assert env.state.done is False

    # Turn 1: structured tool_name + tool_arguments
    obs1 = env.step(
        VeriReadAction(
            tool_name="crop_zoom",
            tool_arguments={"x0": 50, "y0": 50, "x1": 750, "y1": 500},
        )
    )
    assert obs1.done is False
    assert obs1.turn == 1
    assert obs1.tool_calls_used == 1
    assert obs1.image_data_url and obs1.image_data_url.startswith("data:image/")
    assert len(obs1.tool_feedback) == 1 and obs1.tool_feedback[0]["ok"] is True

    # Turn 2: raw <tool_call> string
    obs2 = env.step(
        VeriReadAction(
            response='<tool_call>{"name": "grid_overlay", "arguments": {"step": 200}}</tool_call>'
        )
    )
    assert obs2.done is False
    assert obs2.turn == 2
    assert obs2.tool_calls_used == 2

    # Turn 3: final answer -> verifiable reward >= 0.90
    obs3 = env.step(VeriReadAction(response=spec.target_text or ""))
    assert obs3.done is True
    assert obs3.truncated is False
    assert obs3.reward is not None and obs3.reward >= 0.90, obs3.reward_breakdown
    assert obs3.reward_breakdown is not None
    assert env.state.done is True
    assert env.state.step_count == 3
    assert env.state.tool_calls_used == 2

    # Verify client payload serialization & result/state parsing round-trip
    client = VeriReadOpenEnvClient(base_url="http://localhost:8000")
    payload = client._step_payload(
        VeriReadAction(tool_name="crop_zoom", tool_arguments={"x0": 0, "y0": 0, "x1": 500, "y1": 500})
    )
    assert payload["tool_name"] == "crop_zoom"
    parsed = client._parse_result({"observation": obs3.model_dump(), "reward": obs3.reward, "done": True})
    assert parsed.done is True
    assert parsed.reward == obs3.reward
    assert parsed.observation.task_id == spec.task_id
    st = client._parse_state(env.state.model_dump())
    assert st.episode_id == "ep-openenv-1" and st.done is True


def test_frontier_batch_mode_openai_and_gemini(tmp_path: Path, monkeypatch):
    """Turn-by-turn Batch API runner handles multi-turn tools, Gemini thought signatures, and 50%-off billing."""
    import importlib.util

    script_path = Path(__file__).resolve().parents[1] / "examples" / "eval_frontier_models.py"
    spec_mod = importlib.util.spec_from_file_location("eval_frontier_models", script_path)
    assert spec_mod is not None and spec_mod.loader is not None
    efm = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(efm)

    ds = _make_sample_dataset(tmp_path)
    sample = ds.get("A1__easy_1")
    task = TaskGenerator(dataset=ds).generate(
        sample,
        task_complexity=0.80,
        rng=random.Random(9),
        forced_task_type="grounded_ocr",
        forced_format="json_pixels",
    )

    # 1. Chunking helper splits lines cleanly under byte cap
    chunks = efm._chunk_jsonl_lines([b"aaaa\n", b"bbbb\n", b"cccc\n"], max_bytes=10)
    assert len(chunks) == 2 and b"".join(chunks) == b"aaaa\nbbbb\ncccc\n"

    # 2. OpenAI Responses Batch: Turn 0 tool call -> Turn 1 final answer with previous_response_id
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    monkeypatch.delenv("OPENAI_API_KEY_EVAL", raising=False)
    seen_openai: list[list[dict]] = []

    def fake_openai_batch(api_key, turn_idx, req_lines, poll_interval, max_chunk_mb=150):
        seen_openai.append(req_lines)
        cid = req_lines[0]["custom_id"]
        if turn_idx == 0:
            return (
                {
                    cid: {
                        "id": "resp_turn0",
                        "usage": {"input_tokens": 1000, "output_tokens": 200},
                        "output": [
                            {
                                "type": "function_call",
                                "call_id": "call_oai_1",
                                "name": "crop_zoom",
                                "arguments": json.dumps({"x0": 50, "y0": 50, "x1": 750, "y1": 500}),
                            }
                        ],
                    }
                },
                {},
            )
        return (
            {
                cid: {
                    "id": "resp_turn1",
                    "usage": {"input_tokens": 1500, "output_tokens": 300},
                    "output": [
                        {
                            "type": "message",
                            "content": [{"type": "output_text", "text": task.target_text or ""}],
                        }
                    ],
                }
            },
            {},
        )

    monkeypatch.setattr(efm, "_run_openai_batch_turn", fake_openai_batch)
    oai_out = tmp_path / "openai_batch.jsonl"
    oai_rows = efm.run_batch_episodes(
        specs=[task],
        model="gpt-6.3-astra",
        provider="auto",
        reasoning_effort="xhigh",
        max_turns=4,
        max_tokens=16384,
        enable_tools=True,
        out_path=oai_out,
        poll_interval=0.01,
    )
    assert len(oai_rows) == 1 and oai_rows[0]["error"] is None
    assert oai_rows[0]["batch_mode"] is True
    assert oai_rows[0]["turns_used"] == 2 and oai_rows[0]["tool_calls_used"] == 1
    assert oai_rows[0]["reward_total"] >= 0.90
    assert seen_openai[1][0]["body"]["previous_response_id"] == "resp_turn0"
    # Verify 50% batch discount: (2500 * 8 + 500 * 40) / 1e6 * 0.5 = 0.02
    assert abs(oai_rows[0]["cost_usd"] - 0.02) < 1e-6

    # 3. Gemini Batch: Turn 0 functionCall with thoughtSignature -> Turn 1 preserves signature & scores >= 0.90
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    seen_gemini: list[list[dict]] = []

    def fake_gemini_batch(api_key, model, turn_idx, req_lines, poll_interval):
        seen_gemini.append(req_lines)
        key = req_lines[0]["key"]
        if turn_idx == 0:
            return (
                {
                    key: {
                        "usageMetadata": {"promptTokenCount": 1000, "candidatesTokenCount": 100, "thoughtsTokenCount": 400},
                        "candidates": [
                            {
                                "content": {
                                    "role": "model",
                                    "parts": [
                                        {
                                            "functionCall": {
                                                "id": "gcall_1",
                                                "name": "crop_zoom",
                                                "args": {"x0": 50, "y0": 50, "x1": 750, "y1": 500},
                                            },
                                            "thoughtSignature": "opaque_sig_xyz",
                                        }
                                    ],
                                }
                            }
                        ],
                    }
                },
                {},
            )
        return (
            {
                key: {
                    "usageMetadata": {"promptTokenCount": 2000, "candidatesTokenCount": 200, "thoughtsTokenCount": 300},
                    "candidates": [
                        {
                            "content": {
                                "role": "model",
                                "parts": [{"text": task.target_text or ""}],
                            }
                        }
                    ],
                }
            },
            {},
        )

    monkeypatch.setattr(efm, "_run_gemini_batch_turn", fake_gemini_batch)
    gem_out = tmp_path / "gemini_batch.jsonl"
    gem_rows = efm.run_batch_episodes(
        specs=[task],
        model="gemini-4-carbon",
        provider="auto",
        reasoning_effort="xhigh",
        max_turns=4,
        max_tokens=16384,
        enable_tools=True,
        out_path=gem_out,
        poll_interval=0.01,
    )
    assert len(gem_rows) == 1 and gem_rows[0]["error"] is None
    assert gem_rows[0]["batch_mode"] is True
    assert gem_rows[0]["turns_used"] == 2 and gem_rows[0]["tool_calls_used"] == 1
    assert gem_rows[0]["reward_total"] >= 0.90
    # Verify thoughtSignature was echoed back verbatim on Turn 1
    turn1_contents = seen_gemini[1][0]["request"]["contents"]
    assert turn1_contents[1]["parts"][0]["thoughtSignature"] == "opaque_sig_xyz"
    assert turn1_contents[2]["parts"][0]["functionResponse"]["id"] == "gcall_1"
    # Verify 50% batch discount including thoughtsTokenCount: (3000 * 4 + 1000 * 20) / 1e6 * 0.5 = 0.016
    assert abs(gem_rows[0]["cost_usd"] - 0.016) < 1e-6


def test_plain_text_and_markdown_unwrap_invariance(tmp_path: Path):
    """Reflowing/unwrapping soft line breaks in plain_text/markdown should not be penalized, while structured formats still enforce line-level matching."""
    ds = _make_sample_dataset(tmp_path)
    sample = ds.get("A1__easy_1")
    gen = TaskGenerator(dataset=ds)
    eng = RewardEngine()

    gt_lines = [ln.text for _, _, ln in sample.annotation.all_lines(include_illegible_empty=False)]
    assert len(gt_lines) >= 2
    unwrapped = " ".join(gt_lines)

    for fmt in ("plain_text", "markdown"):
        spec = gen.generate(
            sample,
            task_complexity=0.50,
            rng=random.Random(19),
            forced_task_type="full_ocr",
            forced_format=fmt,
        )
        rb = eng.score(spec, unwrapped)
        assert rb.text_reward >= 0.98, f"{fmt} should be invariant to paragraph unwrapping: {rb.to_dict()}"
        assert rb.total >= 0.98, rb.to_dict()

    # Structured line format (json_lines) must still penalize merging lines into one
    spec_json = gen.generate(
        sample,
        task_complexity=0.50,
        rng=random.Random(19),
        forced_task_type="full_ocr",
        forced_format="json_lines",
    )
    merged_json = json.dumps({"lines": [unwrapped]})
    rb_json = eng.score(spec_json, merged_json)
    assert rb_json.text_reward < 0.85, f"json_lines should penalize collapsed lines: {rb_json.to_dict()}"


def test_grounding_scale_clarity_and_grid_credit(tmp_path: Path):
    """Pixel strict_schema_ocr & sync_task_pixel_size always state WxH; norm100 clarifies NOT 0-1000; grid_overlay earns quality-gated credit on grounded_ocr."""
    from dataclasses import replace
    from veriread.tasks import sync_task_pixel_size
    from veriread.tools import ToolCallRecord

    ds = _make_sample_dataset(tmp_path)
    sample = ds.get("A1__easy_1")
    gen = TaskGenerator(dataset=ds)

    # 1. json_canonical explicitly clarifies 0.0-100.0 (NOT 0-1000)
    sp_canon = gen.generate(sample, 0.90, random.Random(3), forced_task_type="grounded_ocr", forced_format="json_canonical")
    assert "NOT 0–1000" in sp_canon.prompt

    # 2. strict_schema_ocr pixel tasks include WxH in both schema description and prompt, and sync_task_pixel_size injects WxH even when same_size
    pixel_specs = [
        gen.generate(sample, 0.85, random.Random(s), forced_task_type="strict_schema_ocr")
        for s in range(40)
    ]
    pix = next(sp for sp in pixel_specs if sp.dynamic_spec and sp.dynamic_spec.coord_scale == "pixel" and sp.dynamic_spec.box_key)
    w, h = pix.image_size
    assert f"{w}x{h}" in pix.prompt
    assert f"{w}x{h}" in json.dumps(pix.json_schema)

    # Legacy manifest task missing WxH in prompt gets it injected by sync_task_pixel_size even at same size
    legacy = replace(pix, prompt="Emit strict JSON matching schema.")
    synced = sync_task_pixel_size(legacy, (w, h))
    assert f"{w}x{h}" in synced.prompt

    # 3. Positive tool bonuses are disabled (pure outcome accuracy + penalty-only tool hygiene)
    eng = RewardEngine()
    rec = ToolCallRecord(name="grid_overlay", arguments={"step": 200}, ok=True, turn=1)
    rb = eng.score(sp_canon, sp_canon.target_text or "", tool_calls_used=1, tool_history=[rec])
    assert rb.tool_bonus == 0.0, f"Expected zero positive tool bonus, got {rb.to_dict()}"


def test_batch_checkpoint_budget_and_tool_cap(tmp_path: Path, monkeypatch):
    """Batch eval enforces max_tool_calls, stops cleanly at max_budget_usd saving checkpoint, and resumes from saved turn without re-running Turn 0."""
    import importlib.util

    ds = _make_sample_dataset(tmp_path)
    sample = ds.get("A1__easy_1")
    task = TaskGenerator(dataset=ds).generate(
        sample, task_complexity=0.50, rng=random.Random(13), forced_task_type="full_ocr", forced_format="plain_text"
    )

    spec_mod = importlib.util.spec_from_file_location(
        "eval_frontier_models_guard",
        Path(__file__).resolve().parents[1] / "examples" / "eval_frontier_models.py",
    )
    assert spec_mod and spec_mod.loader
    efm = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(efm)
    monkeypatch.setenv("GEMINI_API_KEY_PAID", "fake-gem-key")

    seen_turns: list[int] = []
    seen_tools: list[bool] = []

    def fake_gemini_batch(api_key, model, turn_idx, req_lines, poll_interval=1.0, adopt_batches=None, adopt_files=None, on_submitted=None):
        seen_turns.append(turn_idx)
        seen_tools.append("tools" in req_lines[0]["request"])
        if on_submitted is not None:
            on_submitted([f"batches/fake_t{turn_idx}"], [])
        key = req_lines[0]["key"]
        if turn_idx == 0:
            # 1 tool call, costing (10000*4 + 5000*20)/1e6 * 0.5 = $0.070
            return (
                {
                    key: {
                        "usageMetadata": {"promptTokenCount": 10000, "candidatesTokenCount": 2000, "thoughtsTokenCount": 3000},
                        "candidates": [{
                            "content": {
                                "role": "model",
                                "parts": [{"functionCall": {"name": "grid_overlay", "args": {"step": 200}}}],
                            }
                        }],
                    }
                },
                {},
            )
        # Turn 1: final answer
        return (
            {
                key: {
                    "usageMetadata": {"promptTokenCount": 12000, "candidatesTokenCount": 500, "thoughtsTokenCount": 500},
                    "candidates": [{"content": {"role": "model", "parts": [{"text": task.target_text or ""}]}}],
                }
            },
            {},
        )

    monkeypatch.setattr(efm, "_run_gemini_batch_turn", fake_gemini_batch)
    out_p = tmp_path / "gemini-4-carbon.jsonl"

    # Run 1: max_budget_usd=0.05 stops right after Turn 0 ($0.07 >= $0.05) and saves checkpoint at turn 1
    rows1 = efm.run_batch_episodes(
        specs=[task],
        model="gemini-4-carbon",
        provider="auto",
        reasoning_effort="high",
        max_turns=5,
        max_tokens=16384,
        enable_tools=True,
        out_path=out_p,
        poll_interval=0.01,
        max_tool_calls=1,
        max_budget_usd=0.05,
    )
    assert rows1 == []
    assert seen_turns == [0]
    ckpt_file = tmp_path / ".batch_state_gemini-4-carbon" / "batch_checkpoint.json"
    assert ckpt_file.exists()
    ck = json.loads(ckpt_file.read_text())
    assert ck["turn_idx"] == 1
    assert ck["active"][task.task_id]["prompt_tokens"] == 10000

    # Run 2: resume with higher budget -> must start directly at turn 1 (NOT re-run turn 0),
    # must drop tools because max_tool_calls=1 was already reached, and preserve cumulative cost!
    rows2 = efm.run_batch_episodes(
        specs=[task],
        model="gemini-4-carbon",
        provider="auto",
        reasoning_effort="high",
        max_turns=5,
        max_tokens=16384,
        enable_tools=True,
        out_path=out_p,
        poll_interval=0.01,
        max_tool_calls=1,
        max_budget_usd=10.0,
    )
    assert len(rows2) == 1
    assert seen_turns == [0, 1], f"Should resume at turn 1 without re-running turn 0: {seen_turns}"
    assert seen_tools == [True, False], f"Tools should be disabled once max_tool_calls=1 is reached: {seen_tools}"
    # Cumulative tokens: prompt=22000, completion=6000 -> (22000*4 + 6000*20)/1e6 * 0.5 = $0.104
    assert rows2[0]["prompt_tokens"] == 22000
    assert rows2[0]["completion_tokens"] == 6000
    assert abs(rows2[0]["cost_usd"] - 0.104) < 1e-6
    assert not ckpt_file.exists()


def test_external_audit_probe_fixes(tmp_path: Path):
    """Regression suite covering every reward exploit, tool bug, curriculum bug, and env scaling bug from the audit."""
    from veriread.adapters.fireworks_adapter import AdaptiveTaskSampler, shape_training_reward as fw_shape
    from veriread.adapters.tinker_adapter import shape_training_reward as tk_shape
    from veriread.rewards import RewardBreakdown, _raster_mask_iou
    from veriread.tasks import TaskSpec
    from veriread.tools import ToolCall, VisualToolExecutor

    ds = _make_sample_dataset(tmp_path)
    eng = RewardEngine()

    # 1. Abstention hedge blocked
    sp_unans = TaskSpec(
        task_id="t_unans", sample_id="s1", code="A1", image_path="", image_size=(800, 600),
        task_type="vqa_unanswerable", output_format="vqa_short", prompt="?",
        image_complexity=0.5, task_complexity=0.5,
        target_vqa={"kind": "unanswerable", "answer": "UNANSWERABLE"},
    )
    assert eng.score(sp_unans, "Acme Corp n/a").total == 0.0
    assert eng.score(sp_unans, "n/a").total == 1.0
    assert eng.score(sp_unans, "Not found.").total == 1.0

    # 2. Color enumeration blocked
    sp_col = TaskSpec(
        task_id="t_col", sample_id="s1", code="A1", image_path="", image_size=(800, 600),
        task_type="vqa_attribute", output_format="vqa_short", prompt="?",
        image_complexity=0.5, task_complexity=0.5,
        target_vqa={"kind": "color", "answer": "#0000FF", "family": "blue"},
    )
    assert eng.score(sp_col, "black white gray red orange yellow green blue").total == 0.0
    assert eng.score(sp_col, "blue").total == 0.85

    # 3. Repetition penalty respects ground truth (receipt with 9 identical lines)
    receipt_lines = [TextLine(text="1 x Coffee 3.50", polygon=[Point(x=5, y=5 + i * 5), Point(x=60, y=5 + i * 5), Point(x=60, y=9 + i * 5), Point(x=5, y=9 + i * 5)]) for i in range(9)]
    receipt_ann = OCRAnnotation(objects=[Text(lines=receipt_lines)])
    receipt_txt = "\n".join(["1 x Coffee 3.50"] * 9)
    sp_rcpt = TaskSpec(
        task_id="t_rcpt", sample_id="s1", code="A5", image_path="", image_size=(800, 600),
        task_type="full_ocr", output_format="plain_text", prompt="Read",
        image_complexity=0.5, task_complexity=0.5, target_annotation=receipt_ann, target_text=receipt_txt,
    )
    rb_rcpt = eng.score(sp_rcpt, receipt_txt)
    assert rb_rcpt.total >= 0.99 and rb_rcpt.details["repetition_loop"] is False

    # 4. Truncation on empty-target task must score 0.0 (not 0.85)
    empty_ann = OCRAnnotation(objects=[], no_text=True)
    sp_empty = TaskSpec(
        task_id="t_empty", sample_id="s1", code="B12", image_path="", image_size=(800, 600),
        task_type="neg_no_text", output_format="plain_text", prompt="Read",
        image_complexity=0.2, task_complexity=0.5, target_annotation=empty_ann, target_text="",
    )
    assert eng.score(sp_empty, "", truncated=True).total == 0.0
    # 5a. Hallucinating text on no-text image must score 0.0 (no 0.25 floor)
    assert eng.score(sp_empty, "HELLO WORLD").total == 0.0

    # 5b. Junk floors removed ("x" on full_ocr and unit_test_ocr)
    sample_a1 = ds.get("A1__easy_1")
    sp_full = TaskGenerator(dataset=ds).generate(sample_a1, 0.5, random.Random(1), forced_task_type="full_ocr", forced_format="plain_text")
    assert eng.score(sp_full, "x").total < 0.05
    sp_ut = TaskGenerator(dataset=ds).generate(sample_a1, 0.5, random.Random(1), forced_task_type="unit_test_ocr", forced_format="plain_text")
    assert eng.score(sp_ut, "x").total < 0.05

    # 6. Scene-text reading order tolerance + Markdown syntax normalization
    b_ann = OCRAnnotation(objects=[
        Text(lines=[TextLine(text="OPEN 24 HOURS", polygon=[Point(x=10, y=10), Point(x=40, y=10), Point(x=40, y=20), Point(x=10, y=20)])]),
        Text(lines=[TextLine(text="FRESH COFFEE", polygon=[Point(x=60, y=10), Point(x=90, y=10), Point(x=90, y=20), Point(x=60, y=20)])]),
    ])
    sp_scene = TaskSpec(
        task_id="t_scene", sample_id="s1", code="B1", image_path="", image_size=(800, 600),
        task_type="full_ocr", output_format="plain_text", prompt="Read",
        image_complexity=0.6, task_complexity=0.5, target_annotation=b_ann,
    )
    assert eng.score(sp_scene, "FRESH COFFEE\nOPEN 24 HOURS").total >= 0.80

    md_ann = OCRAnnotation(objects=[
        Text(lines=[TextLine(text="Item Price", polygon=[Point(x=10, y=10), Point(x=90, y=10), Point(x=90, y=20), Point(x=10, y=20)])]),
        Text(lines=[TextLine(text="Tea 3.00", polygon=[Point(x=10, y=25), Point(x=90, y=25), Point(x=90, y=35), Point(x=10, y=35)])]),
    ])
    sp_md = TaskSpec(
        task_id="t_md", sample_id="s1", code="A1", image_path="", image_size=(800, 600),
        task_type="full_ocr", output_format="markdown", prompt="Read",
        image_complexity=0.3, task_complexity=0.5, target_annotation=md_ann,
    )
    assert eng.score(sp_md, "| **Item** | **Price** |\n| --- | --- |\n| Tea | 3.00 |").total >= 0.99

    # 7. ocr_verify_correct long-page cliff fixed
    clean_lines = [f"Line {i:03d}: The quick brown fox jumps over the lazy dog 1234567890." for i in range(70)]
    draft_lines = list(clean_lines)
    draft_lines[35] = draft_lines[35].replace("brown", "br0wn")
    fixed_with_1_typo = list(clean_lines)
    fixed_with_1_typo[10] = fixed_with_1_typo[10].replace("quick", "quikc")
    sp_vc = TaskSpec(
        task_id="t_vc", sample_id="s1", code="A1", image_path="", image_size=(800, 600),
        task_type="ocr_verify_correct", output_format="vqa_json", prompt="Verify",
        image_complexity=0.5, task_complexity=0.7,
        target_vqa={"kind": "verify_correct", "status": "corrected", "draft_text": "\n".join(draft_lines), "clean_text": "\n".join(clean_lines)},
    )
    rb_fixed = eng.score(sp_vc, json.dumps({"status": "corrected", "corrected_text": "\n".join(fixed_with_1_typo)}))
    rb_echo = eng.score(sp_vc, json.dumps({"status": "corrected", "corrected_text": "\n".join(draft_lines)}))
    assert rb_fixed.total >= 0.95, rb_fixed.to_dict()
    assert rb_echo.total <= 0.16, rb_echo.to_dict()

    # 8. Yes/no startswith bug fixed
    sp_yn = TaskSpec(
        task_id="t_yn", sample_id="s1", code="A1", image_path="", image_size=(800, 600),
        task_type="vqa_rule_logic", output_format="vqa_short", prompt="?",
        image_complexity=0.3, task_complexity=0.5, target_vqa={"kind": "yes_no", "answer": "no"},
    )
    for bad_no in ("None of these", "Not sure", "Nothing"):
        assert eng.score(sp_yn, bad_no).total == 0.0
    assert eng.score(sp_yn, "No, it is not.").total == 1.0

    # 9. Cumulative orientation (2x rotate_view(90)) + tool composition (rotate -> crop) + aux spam penalty
    img_p = tmp_path / "rect_400x200.png"
    im_rect = Image.new("RGB", (400, 200), (255, 255, 255))
    im_rect.save(img_p)
    ex = VisualToolExecutor(img_p)
    r1 = ex.execute(ToolCall("rotate_view", {"angle_deg": 90}), turn=1, encode_data_url=False)
    r2 = ex.execute(ToolCall("rotate_view", {"angle_deg": 90}), turn=2, encode_data_url=False)
    assert r1.ok and r2.ok and r2.record is not None and not r2.record.is_duplicate

    sp_rot180 = TaskSpec(
        task_id="t_r180", sample_id="s1", code="A1", image_path=str(img_p), image_size=(400, 200),
        task_type="orientation_trap", output_format="plain_text", prompt="Read",
        image_complexity=0.5, task_complexity=0.5, image_transform="rot180",
        target_annotation=b_ann,
    )
    rb_rot = eng.score(sp_rot180, "OPEN 24 HOURS\nFRESH COFFEE", tool_calls_used=2, tool_history=ex.history)
    assert rb_rot.details["fixed_orientation"] is True and rb_rot.details["duplicate_calls"] == 0 and rb_rot.tool_bonus == 0.0

    # rotate_view(90) -> crop_zoom composes on rotated 200x400 image (half width=100, full height=400)
    ex_comp = VisualToolExecutor(img_p)
    ex_comp.execute(ToolCall("rotate_view", {"angle_deg": 90}), turn=1, encode_data_url=False)
    rc = ex_comp.execute(ToolCall("crop_zoom", {"x0": 0, "y0": 0, "x1": 500, "y1": 1000, "scale": 1.0}), turn=2, encode_data_url=False)
    assert rc.image_size == (100, 400), f"Expected rotated crop (100, 400), got {rc.image_size}"

    # 5 mask_region calls are penalized and base_total stays separate from total
    ex_spam = VisualToolExecutor(img_p)
    for k in range(5):
        ex_spam.execute(ToolCall("mask_region", {"x0": k * 100, "y0": 0, "x1": k * 100 + 80, "y1": 80}), turn=k + 1, encode_data_url=False)
    rb_spam = eng.score(sp_scene, "OPEN 24 HOURS\nFRESH COFFEE", tool_calls_used=5, tool_history=ex_spam.history)
    assert rb_spam.tool_bonus < 0.0 and rb_spam.base_total > rb_spam.total

    # 10. Core env.reset syncs pixel tasks to max_image_side
    big_p = tmp_path / "big_3200x2400.png"
    Image.new("RGB", (3200, 2400), (255, 255, 255)).save(big_p)
    from veriread.dataset import OCRSample
    from veriread.difficulty import score_image_complexity
    big_s = OCRSample("A1__big", "A1", big_p, b_ann, {"id": "big", "code": "A1", "width": 3200, "height": 2400}, score_image_complexity(b_ann, code="A1"))
    env = MultiTurnOCREnv(ds, max_image_side=1600)
    obs = env.reset(seed=0, sample=big_s, task_type="grounded_ocr", output_format="json_pixels")
    assert "1600x1200" in obs.user_prompt and env._task is not None and env._task.image_size == (1600, 1200)

    # 11. Fireworks AdaptiveTaskSampler sorts by complexity.score + aligned shaping
    sampler = AdaptiveTaskSampler(ds)
    scores = [s.complexity.score for s in sampler._by_img_c]
    assert scores == sorted(scores) and scores[0] < scores[-1]
    assert abs(fw_shape(RewardBreakdown(total=0.85), 2.0) - tk_shape(0.85, 2.0)) < 1e-9

    # 12. True polygon mask IoU distinguishes rotated diagonal polygon from its axis-aligned bbox
    diag_poly = [Point(x=10, y=50), Point(x=50, y=10), Point(x=90, y=50), Point(x=50, y=90)]
    bbox_poly = [Point(x=10, y=10), Point(x=90, y=10), Point(x=90, y=90), Point(x=10, y=90)]
    assert _raster_mask_iou([diag_poly], [bbox_poly]) < 0.55

    # 13. Core env keeps native resolution for crop_zoom while syncing pixel task to max_image_side
    assert env._executor is not None and env._executor.orig_size == (3200, 2400)
    crop_res = env._executor.execute(ToolCall("crop_zoom", {"x0": 0, "y0": 0, "x1": 250, "y1": 250, "scale": 1.0}), turn=1, encode_data_url=False)
    assert crop_res.image_size == (800, 600), f"Expected native-res quarter crop (800, 600), got {crop_res.image_size}"

    # 14. ocr_verify_correct with space-joined single-line prediction does not crash or score 0
    rb_joined = eng.score(sp_vc, json.dumps({"status": "corrected", "corrected_text": " ".join(clean_lines)}))
    assert rb_joined.total >= 0.95 and rb_joined.format_reward == 1.0, rb_joined.to_dict()

    # 15. Crop after 180-deg rotation on target text is unmapped back to task frame (not penalized as empty)
    # Text sits at [10..40, 10..20] in task frame -> after rotate_view(180) it sits at [60..90, 80..90] -> 600..900, 800..900
    ex_r180 = VisualToolExecutor(img_p)
    ex_r180.execute(ToolCall("rotate_view", {"angle_deg": 180}), turn=1, encode_data_url=False)
    ex_r180.execute(ToolCall("crop_zoom", {"x0": 600, "y0": 800, "x1": 900, "y1": 900, "scale": 1.0}), turn=2, encode_data_url=False)
    rb_rcrop = eng.score(sp_rot180, "OPEN 24 HOURS\nFRESH COFFEE", tool_calls_used=2, tool_history=ex_r180.history)
    assert rb_rcrop.details["empty_crops"] == 0 and rb_rcrop.details["grounded_hits"] == 1 and rb_rcrop.tool_bonus == 0.0, rb_rcrop.to_dict()

    # 16. A4/A14/A19 manuscripts/maps get order-tolerant plain_text scoring; #808080 does not farm ~0.5 on red; Tinker shape_reward defaults False
    sp_a4 = TaskSpec(
        task_id="t_a4", sample_id="s1", code="A4", image_path="", image_size=(800, 600),
        task_type="full_ocr", output_format="plain_text", prompt="Read",
        image_complexity=0.8, task_complexity=0.5, target_annotation=b_ann,
    )
    assert eng.score(sp_a4, "FRESH COFFEE\nOPEN 24 HOURS").total >= 0.80
    sp_red = TaskSpec(
        task_id="t_red", sample_id="s1", code="A1", image_path="", image_size=(800, 600),
        task_type="vqa_attribute", output_format="vqa_short", prompt="?",
        image_complexity=0.5, task_complexity=0.5,
        target_vqa={"kind": "color", "answer": "#CC0000", "family": "red"},
    )
    assert eng.score(sp_red, "#808080").total < 0.15
    assert eng.score(sp_red, "#FF0000").total > eng.score(sp_red, "red").total >= 0.85
    sp_blk = TaskSpec(
        task_id="t_blk", sample_id="s1", code="A1", image_path="", image_size=(800, 600),
        task_type="vqa_attribute", output_format="vqa_short", prompt="?",
        image_complexity=0.5, task_complexity=0.5,
        target_vqa={"kind": "color", "answer": "#000000", "family": "black"},
    )
    assert eng.score(sp_blk, "#1A1A1A").total > eng.score(sp_blk, "black").total >= 0.85

    # 17. Echoing a short-cell table draft joined with spaces must NOT farm edit credit on ocr_verify_correct
    tbl_clean = [f"{i:02d}" for i in range(10, 40)]
    tbl_draft = list(tbl_clean)
    tbl_draft[15] = "12"  # collides with existing "12" cell elsewhere in table
    sp_tbl_vc = TaskSpec(
        task_id="t_tbl_vc", sample_id="s1", code="A2", image_path="", image_size=(800, 600),
        task_type="ocr_verify_correct", output_format="vqa_json", prompt="Verify",
        image_complexity=0.5, task_complexity=0.7,
        target_vqa={"kind": "verify_correct", "status": "corrected", "draft_text": "\n".join(tbl_draft), "clean_text": "\n".join(tbl_clean)},
    )
    rb_tbl_echo = eng.score(sp_tbl_vc, json.dumps({"status": "corrected", "corrected_text": " ".join(tbl_draft)}))
    rb_tbl_fix = eng.score(sp_tbl_vc, json.dumps({"status": "corrected", "corrected_text": " ".join(tbl_clean)}))
    assert rb_tbl_echo.total <= 0.16, rb_tbl_echo.to_dict()
    assert rb_tbl_fix.total >= 0.95, rb_tbl_fix.to_dict()

    from veriread.adapters.tinker_adapter import OCRRLDatasetBuilder
    assert OCRRLDatasetBuilder(dataset_root="dummy").shape_reward is False




