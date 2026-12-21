# VeriRead

**VeriRead** is a verifiable multi-turn and single-turn Reinforcement Learning (RL) environment for **OCR, polygon-level visual grounding, structured document parsing, and visual question answering (VQA)**.

Built for training and evaluating multimodal vision-language models (VLMs) with **Tinker**, **TRL**, or custom agent loops, VeriRead pairs deterministic programmatic verifiers with interactive visual inspection tools (`crop_zoom`, `rotate_view`, `flip_view`, `enhance_view`, `draw_ruler`, `grid_overlay`, `mask_region`) and a curated **20,614-image** companion dataset ([`visheratin/veriread`](https://huggingface.co/datasets/visheratin/veriread)) spanning **61 real-world OCR & document categories**.

---

## Key Features

- **100% Verifiable Rewards (No LLM-as-a-Judge):** Deterministic scoring across text fidelity (character/word normalized edit distance), polygon/bbox IoU grounding, numeric/symbolic/table VQA, strict JSON-schema conformance, reading-order grouping, and fine-grained attributes (script, language, text type, color, legibility).
- **Interactive Visual Inspection Tools:** Multi-turn episodes allow the model to zoom into tiny text, un-rotate or un-mirror orientation traps, boost contrast on faded scans, overlay coordinate grids/rulers, or mask distractors — with grounded tool-use credit gated on answer quality.
- **Mixed Multi-Turn & Single-Turn Training:** Supports mixing multi-turn tool-assisted episodes (`enable_tools=True`, `max_turns=5`) with direct single-turn no-tool episodes (`single_turn_prob=0.30`, emphasizing Markdown/plain-text transcription and direct VQA) for stronger generalization to both agentic and single-pass OCR benchmarks.
- **Two-Knob Category-Stratified Curriculum:** Smoothly schedules both `image_complexity` and `task_complexity` while sampling uniformly across all 61 visual categories to prevent majority-category skew.
- **GRPO / CISPO RL Hygiene:** Includes convex reward sharpening with high-accuracy threshold bonuses (`shape_training_reward`), near-constant dead-group suppression (`min_group_reward_std`), repetition-loop detection, and unshaped `[0, 1]` evaluation metrics.
- **Framework Adapters Out of the Box:** Ready-to-run adapters for **Tinker Cookbook** (`OCRRLDatasetBuilder`, `OCRMessageEnv`, `OCREnvGroupBuilder`), **Hugging Face TRL**, and **OpenRouter / OpenAI-compatible** evaluation harnesses.

---

## Companion Dataset

The official release dataset lives on Hugging Face at **[`visheratin/veriread`](https://huggingface.co/datasets/visheratin/veriread)**:

| Split | Images | Categories | Description |
|---|---:|---:|---|
| `train` | **20,309** | 61 / 61 | Gold-quality, EXIF-clean, deduplicated training images |
| `test` | **305** | 61 / 61 | Manually audited & visually verified benchmark (exact **5 images per category**) |
| **Total** | **20,614** | **61** | Zero overlap between `train` and `test`; includes `eval_manifest_305.jsonl` |

---

## Installation

```bash
git clone https://github.com/visheratin/veriread.git
cd veriread
pip install -e ".[hf,dev]"
```

Optional extras:
- `pip install -e ".[tinker]"` — Tinker + Tinker Cookbook + `tml-renderers` + `chz`
- `pip install -e ".[trl]"` — Hugging Face TRL adapter
- `pip install -e ".[dev]"` — `pytest` test suite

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
    dataset_root="/data/veriread",
    eval_manifest_path="/data/eval_manifest_305.jsonl",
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

## Visual Inspection Tools

All spatial coordinates use a normalized `[0, 1000]` image frame:

| Tool | Purpose |
|---|---|
| `crop_zoom(x0, y0, x1, y1, scale)` | Crop and upscale dense, tiny, or distant text regions |
| `rotate_view(angle_deg)` | Rotate the image (`90`, `180`, `270`, or arbitrary angle) to fix orientation traps |
| `flip_view(direction)` | Un-mirror horizontally or vertically flipped text |
| `enhance_view(mode)` | Boost contrast, sharpen, binarize, or invert low-contrast / faded text |
| `draw_ruler(axis, position)` | Draw calibrated reference lines to verify alignment & coordinates |
| `grid_overlay(rows, cols)` | Overlay a labeled coordinate grid for precise polygon/bbox grounding |
| `mask_region(x0, y0, x1, y1)` | Mask distracting regions or clutter |

---

## Task Taxonomy (20 Verifiable Task Types)

- **Full & Structured OCR:** `full_ocr` (`plain_text`, `markdown`, `xml_tagged`, `json_lines`, `json_blocks`, `json_dynamic`), `grounded_ocr` (canonical polygon/bbox + attributes), `strict_schema_ocr` (dynamically sampled JSON Schema conformance), `unit_test_ocr` (targeted substring/regex/count assertions).
- **Targeted & Filtered OCR:** `region_ocr` (crop-box transcription), `filtered_ocr` (filter by script/language/type), `spot_text` (locate specific text with coordinates), `ocr_verify_correct` (audit and fix a corrupted draft transcript).
- **Visual Robustness:** `orientation_trap` (synthetic 90°/180°/270° rotation or horizontal mirror requiring visual rectification), `neg_no_text` (abstain cleanly on blank/no-text scenes).
- **Document & Grounded VQA:** `vqa_grounded` (answer + supporting bounding box), `vqa_numeric_reasoning` (sum/diff/min/max/count over extracted numbers), `table_cell_relation` (row/column/adjacent cell lookups), `vqa_rule_logic` (time/limit/prohibition rules), `vqa_spatial`, `vqa_reading_order`, `vqa_attribute`, `vqa_count`, `vqa_presence`, `vqa_unanswerable`.

---

## Reward Design

Each episode returns a decomposed `RewardBreakdown`:
- `text_reward`: Normalized character/line edit similarity (reading-order & Hungarian-matched).
- `geometry_reward`: Hungarian-matched polygon/bbox IoU.
- `vqa_reward`: Exact/numeric/set/grounded VQA verifier (smooth `0.50*ans + 0.35*geom + 0.15*sqrt(ans*geom)` for `vqa_grounded`).
- `format_reward`: Strict parser & JSON-Schema validator check.
- `grouping_reward` & `attribute_reward`: Block-level grouping and metadata fidelity.
- `tool_bonus`: Small grounded credit for crops hitting target boxes or fixing orientation (gated on final answer quality ≥ 0.60), with penalties for duplicate/empty/excess calls.
- **Training Shaping (train-only):** `shape_training_reward` applies convex sharpening (`0.5*r + 0.5*r^2 + 0.25*(r>=0.85) + 0.25*(r>=0.95)`) scaled by `2.0`, while `min_group_reward_std` flattens dead near-constant groups for GRPO/CISPO. Eval always uses raw `[0, 1]` rewards.

---

## Repository Structure

```text
veriread/
├── veriread/
│   ├── schema.py                 # Canonical Pydantic OCRAnnotation schema
│   ├── dataset.py                # HF Hub Parquet, local mirror, & JSONL loaders
│   ├── difficulty.py             # Image complexity & metadata scoring
│   ├── curriculum.py             # Two-knob category-stratified curriculum scheduler
│   ├── tasks.py                  # Dynamic 20-task generator (multi-turn & single-turn)
│   ├── formats.py                # 7 output formats & dynamic JSON Schema generator
│   ├── prompts.py                # Diverse prompt templates
│   ├── tools.py                  # 7 deterministic PIL visual inspection tools
│   ├── transforms.py             # Geometric transforms for orientation traps
│   ├── verifiers.py              # Numeric, table, rule, unit-test, & corruption verifiers
│   ├── rewards.py                # Verifiable RewardEngine & grounded tool bonus
│   ├── json_schema_validator.py  # Strict JSON Schema conformance checker
│   ├── rl_hygiene.py             # Group-aware splitting & frozen eval manifests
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
    └── test_env.py               # 18 unit tests covering env, tools, rewards, & adapters
```

---

## Running Tests

```bash
pytest -q
```

## License

Apache 2.0 — see [LICENSE](LICENSE).
