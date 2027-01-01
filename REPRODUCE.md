# Reproducing VeriRead RL Training & External Benchmarks

This guide documents how to reproduce:
1. Local OpenEnv server & environment verification
2. Multi-turn RL training on **VeriRead** (`visheratin/veriread`, 19,952 train / 305 test images across 61 categories)
3. Full **2,605-sample OCRBench v2.2 Public** out-of-distribution transfer evaluation (`1,816` EN + `789` CN, `--offline` deterministic scoring, `16,384` max completion tokens)

---

## 1. Environment Setup & Unit Tests

```bash
git clone https://github.com/visheratin/veriread.git
cd veriread
pip install -e ".[hf,dev]"
pytest -q
```

### Optional: Launch OpenEnv Server

```bash
pip install -e ".[openenv]"
VERIREAD_DATASET=visheratin/veriread VERIREAD_SPLIT=test \
  uvicorn veriread_openenv.server.app:app --host 0.0.0.0 --port 8000
```

See [veriread_openenv/README.md](veriread_openenv/README.md) for Docker and `VeriReadOpenEnvClient` usage.

---

## 2. Verified Benchmark Results

All external evaluations use the full **OCRBench v2.2 Public** benchmark (`ling99/OCRBench_v2_2`, 2,605 samples: 1,816 English + 789 Chinese), `max_tokens=16384`, `temperature=1.0`, multi-turn visual tools enabled (`max_turns=8`), and `--offline` programmatic scoring (zero LLM-as-a-judge).

### Summary (Inkling-2-Small, Fireworks RL)

| Benchmark / Split | Base `Inkling-2-Small` | VeriRead RL (Step 100 / 115) | Delta |
|---|---:|---:|---:|
| **VeriRead 305-task Eval** (in-domain) | `65.94` | **`73.45`** *(S100)* | **`+7.51`** |
| **OCRBench v2.2 EN** (`n = 1,816`, OOD) | `75.40` *(5.38 tools/q)* | **`78.29`** *(S115, 4.54 tools/q)* | **`+2.89`** *(-15.6% tools)* |
| **OCRBench v2.2 CN** (`n = 789`, OOD) | `79.92` | **`81.37`** *(S115)* | **`+1.45`** |

### OCRBench v2.2 English Breakdown (`n = 1,816`, Base vs. VeriRead RL Step 115)

| Capability | Base Small | VeriRead RL S115 | Delta |
|---|---:|---:|---:|
| Text Spotting | `45.49` | **`50.74`** | **`+5.25`** |
| Relationship Extraction | `83.48` | **`87.73`** | **`+4.25`** |
| Element Parsing | `89.32` | **`93.33`** | **`+4.01`** |
| Text Detection | `58.10` | **`61.26`** | **`+3.16`** |
| Math | `83.19` | **`86.32`** | **`+3.13`** |
| Knowledge & Reasoning | `75.05` | **`77.29`** | **`+2.24`** |
| Text Recognition | `89.67` | **`91.33`** | **`+1.66`** |
| Visual Text Understanding | `78.86` | `78.37` | `-0.49` |
| **Overall EN (macro over 8)** | **`75.40`** | **`78.29`** | **`+2.89`** |

---

## 3. Reproducing RL Training

### A. Fireworks RL (`Inkling-2-Small`, Modal CPU + Fireworks GPU)

```bash
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run --detach examples/modal_train_fireworks.py \
  --mode train \
  --base-model accounts/fireworks/models/inkling-2-small \
  --training-tier free \
  --dataset-root visheratin/veriread \
  --prompt-groups-per-step 16 \
  --completions-per-prompt 8 \
  --max-turns 8 \
  --max-completion-tokens 10240 \
  --eval-max-completion-tokens 16384 \
  --learning-rate 1e-4 \
  --single-turn-prob 0.30
```

### B. Tinker RL (`Inkling-2-Mini`, Modal CPU + Tinker GPU)

```bash
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run --detach examples/modal_train_tinker.py \
  --mode train \
  --model-name "thinkingmachines/Inkling-2-Mini:peft:65536:free" \
  --dataset-root visheratin/veriread \
  --batch-size 16 \
  --group-size 8 \
  --max-turns 8 \
  --max-tokens 10240 \
  --eval-max-tokens 16384 \
  --learning-rate 1e-4 \
  --kl-penalty-coef 0.01 \
  --single-turn-prob 0.30
```

---

## 4. Reproducing Full OCRBench v2.2 Public Evaluation

```bash
# Evaluate a Fireworks base model or trained checkpoint on full OCRBench v2.2 (2,605 samples)
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run examples/modal_eval_external.py \
  --backend fireworks \
  --model-name accounts/fireworks/models/inkling-2-small \
  --benchmark ocrbench_v2_2 \
  --ocrbench-lang all \
  --ocrbench-max-samples 0 \
  --max-turns 8 \
  --max-tokens 16384 \
  --temperature 1.0 \
  --offline \
  --detach
```

Pass `--backend tinker --model-name <tinker_model> [--checkpoint <tinker_sampler_path>]` or `--backend openai --model-name <model> [--openai-base-url <url>]` to evaluate Tinker checkpoints or OpenAI-compatible VLM endpoints with the exact same evaluator.
