# VeriRead

**VeriRead** is a verifiable multi-turn and single-turn Reinforcement Learning (RL) environment for **OCR, polygon-level visual grounding, structured document parsing, and visual question answering (VQA)**.

Built for training and evaluating multimodal vision-language models (VLMs) with **Tinker**, **TRL**, or custom agent loops, VeriRead pairs deterministic programmatic verifiers with 9 interactive visual inspection tools (`crop_zoom`, `rotate_view`, `flip_view`, `enhance_view`, `grid_overlay`, `highlight_box`, `draw_ruler`, `mask_region`, `reset_view`) and a curated **20,257-image** companion dataset ([`visheratin/veriread`](https://huggingface.co/datasets/visheratin/veriread)) spanning **61 real-world OCR & document categories**.

---

## Key Features

- **100% Verifiable Rewards (No LLM-as-a-Judge):** Deterministic scoring across text fidelity (character edit similarity with `autojunk=False`), polygon/bbox IoU grounding, numeric/symbolic/table VQA, strict JSON-schema conformance, reading-order grouping, and fine-grained attributes (script, language, text type, color, legibility).
- **Interactive Visual Inspection Tools:** Multi-turn episodes allow the model to crop & zoom at full native resolution, un-rotate or un-mirror orientation traps, boost contrast on faded scans, overlay coordinate grids/rulers, or highlight/mask regions — with penalty-only tool hygiene (zero positive tool bonuses).
- **Mixed Multi-Turn & Single-Turn Training:** Supports mixing multi-turn tool-assisted episodes (`enable_tools=True`, `max_turns=5`) with direct single-turn no-tool episodes (`single_turn_prob=0.30`, emphasizing Markdown/plain-text transcription and direct VQA) for stronger generalization to both agentic and single-pass OCR benchmarks.
- **Two-Knob Category-Stratified Curriculum:** Smoothly schedules both `image_complexity` and `task_complexity` while sampling uniformly across all 61 visual categories to prevent majority-category skew.
- **GRPO / CISPO RL Hygiene:** Includes optional smooth convex reward sharpening (`shape_training_reward`), near-constant dead-group suppression (`min_group_reward_std`), GT-aware repetition-loop detection, and unshaped `[0, 1]` evaluation metrics with separate `base_total`.
- **Framework Adapters Out of the Box:** Ready-to-run adapters for **Tinker Cookbook** (`OCRRLDatasetBuilder`, `OCRMessageEnv`, `OCREnvGroupBuilder`), **Hugging Face TRL**, and **OpenRouter / OpenAI-compatible** evaluation harnesses.

---

## Companion Dataset

The official release dataset lives on Hugging Face at **[`visheratin/veriread`](https://huggingface.co/datasets/visheratin/veriread)**:

| Split | Images | Categories | Description |
|---|---:|---:|---|
| `train` | **19,952** | 61 / 61 | Gold-quality, EXIF-baked upright, document-group-isolated training images |
| `test` | **305** | 61 / 61 | Manually audited & visually verified benchmark (exact **5 images per category**) |
| **Total** | **20,257** | **61** | Zero `sample_id` or document `group_id` overlap between `train` and `test`; includes portable `eval_manifest_305.jsonl` |

---

## Installation

```bash
git clone https://github.com/visheratin/veriread.git
cd veriread
pip install -e ".[hf,dev]"
```

Optional extras:
- `pip install -e ".[openenv]"` — [OpenEnv](https://github.com/meta-pytorch/OpenEnv) HTTP/WebSocket server & client (`veriread_openenv/`)
- `pip install -e ".[tinker]"` — Tinker + Tinker Cookbook + `tml-renderers` + `chz`
- `pip install -e ".[trl]"` — Hugging Face TRL adapter
- `pip install -e ".[dev]"` — `pytest` test suite

See [REPRODUCE.md](REPRODUCE.md) for RL training commands and full OCRBench v2.2 Public transfer results (`+7.51` pts in-domain, `+2.89` pts EN / `+1.45` pts CN OOD on `Inkling-2-Small`).

---

## Quickstart

### 1. Load Dataset & Run a Multi-Turn Episode

```python
from veriread import OCRDataset, MultiTurnOCREnv

# Load directly from Hugging Face Hub (images cached locally for visual tools)
ds = OCRDataset.from_hf_dataset("visheratin/veriread", split="train")

env = MultiTurnOCREnv(ds, max_turns=5, enable_tools=True)
obs = env.reset(seed=42, task_complexity=0.75)

# Turn 1: inspect a region of interest (normalized 0..1000 coordinates)
step1 = env.step(
    '<tool_call>{"name": "crop_zoom", "arguments": {"x0": 100, "y0": 150, "x1": 600, "y1": 450}}</tool_call>'
)

# Turn 2: emit final answer -> deterministic verifiable reward
step2 = env.step(final_answer_str)
print("Reward:", step2.reward, step2.info["reward_breakdown"])
```

### 2. Run Tinker RL Training (Local or Modal)

See [examples/train_tinker_rl.py](examples/train_tinker_rl.py) and [examples/modal_train_tinker.py](examples/modal_train_tinker.py):

```python
from veriread.adapters.tinker_adapter import OCRRLDatasetBuilder

builder = OCRRLDatasetBuilder(
    dataset_root="visheratin/veriread",
    eval_manifest_path="/path/to/eval_manifest_305.jsonl",  # optional; image paths auto-resolve by sample_id
    model_name="thinkingmachines/Inkling-2-Mini:peft:65536:free",
    batch_size=16,
    group_size=8,
    num_batches=500,
    max_turns=5,
    single_turn_prob=0.30,
    shape_reward=True,
    reward_scale=2.0,
    min_group_reward_std=0.05,
)
```

---

## Visual Inspection Tools (9 Tools)

All spatial coordinates use a normalized `[0, 1000]` image frame:

| Tool | Purpose |
|---|---|
| `crop_zoom(x0, y0, x1, y1, scale=2.0)` | Crop from the full-resolution image and upscale uniformly (preserving aspect ratio) |
| `rotate_view(angle_deg)` | Rotate the image clockwise (`90`, `180`, `270`, or arbitrary angle) to fix orientation traps |
| `flip_view(direction)` | Un-mirror `"horizontal"` or `"vertical"` flipped text |
| `enhance_view(x0?, y0?, x1?, y1?, contrast=1.6, sharpness=1.8, invert=false)` | Boost contrast/sharpness or invert faded/low-contrast text (full view or crop) |
| `grid_overlay(step=100)` | Overlay a labeled `[0, 1000]` coordinate grid for precise polygon/bbox grounding |
| `highlight_box(x0, y0, x1, y1, color="red", label?, reset=false)` | Draw a translucent bounding box on the visual scratchpad |
| `draw_ruler(orientation="horizontal", pos=500, color="cyan", reset=false)` | Draw a calibrated alignment ruler at `pos` on `[0, 1000]` |
| `mask_region(x0, y0, x1, y1, mode="dim", reset=false)` | Dim, blur, or mask distracting regions on the scratchpad |
| `reset_view()` | Reset the view and visual scratchpad back to the original image |

---

## Task Taxonomy (20 Verifiable Task Types)

- **Full & Structured OCR:** `full_ocr` (`plain_text`, `markdown`, `xml_tagged`, `json_lines`, `json_blocks`, `json_dynamic`), `grounded_ocr` (canonical polygon/bbox + attributes), `strict_schema_ocr` (dynamically sampled JSON Schema conformance), `unit_test_ocr` (targeted presence/absence/reading-order assertions).
- **Targeted & Filtered OCR:** `region_ocr` (crop-box transcription), `filtered_ocr` (filter by script/language/type), `spot_text` (locate all occurrences of specific text with coordinates), `ocr_verify_correct` (audit and fix a corrupted draft transcript).
- **Visual Robustness:** `orientation_trap` (upright control, 90°/180°/270° rotation, or horizontal mirror requiring visual rectification), `neg_no_text` (abstain cleanly on blank/no-text scenes).
- **Document & Grounded VQA:** `vqa_grounded` (answer + supporting `[0, 1000]` bounding box), `vqa_numeric_reasoning` (sum/diff/min/max/count over extracted numbers), `table_cell_relation` (row/column/adjacent cell lookups), `vqa_rule_logic` (time/limit/prohibition rules), `vqa_spatial`, `vqa_reading_order`, `vqa_attribute`, `vqa_count`, `vqa_presence`, `vqa_unanswerable`.

---

## Reward Design

Each episode returns a decomposed `RewardBreakdown`:
- `text_reward`: Normalized character edit similarity (`SequenceMatcher(..., autojunk=False)`, blending `85%` compact + `15%` cased/spaced fidelity across full-page and greedy line matches).
- `geometry_reward`: Two-pass greedy-matched polygon/bbox IoU + high-resolution scanline mask IoU.
- `vqa_reward`: Exact/numeric/set/grounded VQA verifier (smooth `0.45*ans + 0.35*geom + 0.20*sqrt(ans*geom)` for `vqa_grounded`; local edited-line verification for `ocr_verify_correct`).
- `format_reward`: Strict parser & JSON-Schema validator check (`0.70` partial credit for numeric-bound overflows, `0.35` for minor non-bounds schema errors when JSON parses cleanly).
- `grouping_reward` & `attribute_reward`: Block-level grouping and metadata fidelity.
- `tool_bonus`: Penalty-only tool hygiene (`<= 0`, zero positive tool bonuses) penalizing failed, duplicate, empty-crop, or excessive spam tool calls.
- **Training Shaping (train-only):** optional `shape_training_reward` applies smooth convex sharpening (`0.5*r + 0.5*r^2`) scaled by `2.0` identically across Tinker and Fireworks adapters (disabled by default in current runs), while `min_group_reward_std` flattens dead near-constant groups for GRPO/CISPO. Eval always uses raw `[0, 1]` rewards and reports `base_total` (pure accuracy without tool penalties) alongside `total`.

---

## Repository Structure

```text
veriread/
├── veriread/
│   ├── schema.py                 # Canonical Pydantic OCRAnnotation schema
│   ├── dataset.py                # HF Hub Parquet, local mirror (group-safe), & JSONL loaders
│   ├── difficulty.py             # Image complexity & metadata scoring
│   ├── curriculum.py             # Two-knob category-stratified curriculum scheduler
│   ├── tasks.py                  # Dynamic 20-task generator (multi-turn & single-turn)
│   ├── formats.py                # 10 output formats & dynamic JSON Schema generator
│   ├── prompts.py                # Diverse prompt templates
│   ├── tools.py                  # 9 deterministic PIL visual inspection tools
│   ├── transforms.py             # Geometric transforms for orientation traps
│   ├── verifiers.py              # Numeric, table, rule, unit-test, & corruption verifiers
│   ├── rewards.py                # Verifiable RewardEngine & grounded tool bonus
│   ├── json_schema_validator.py  # Strict JSON Schema conformance checker
│   ├── rl_hygiene.py             # Repetition-loop detection & turn loss masking
│   ├── env.py                    # Framework-agnostic MultiTurnOCREnv
│   └── adapters/
│       ├── tinker_adapter.py     # Tinker Cookbook MessageEnv, RLDataset & Builder
│       ├── trl_adapter.py        # Hugging Face TRL reward/dataset adapter
│       └── openrouter_runner.py  # OpenAI/OpenRouter evaluation runner
├── examples/
│   ├── train_tinker_rl.py        # Local Tinker RL training script
│   ├── modal_train_tinker.py     # Modal CPU + Tinker GPU RL training script
│   └── eval_frontier_models.py   # Frontier VLM evaluation harness
└── tests/
    ├── test_env.py               # Unit & invariant test suite
    └── test_review_findings.py   # 19 regression tests from external code review
```

---

## Running Tests

```bash
pytest -q
```

## License

Apache 2.0 — see [LICENSE](LICENSE).
