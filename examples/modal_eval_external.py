"""
Modal CPU evaluator for external OCR & high-resolution VLM benchmarks:
  1. **OCRBench v2 / v2.2** (`ling99/OCRBench_v2` + official `Yuliang-Liu/MultimodalOCR` eval scripts)
     - Reports all 8 English competencies (Recognition, Referring, Spotting, Extraction,
       Parsing, Calculation, Understanding, Reasoning) + Average, and 5 Chinese competencies.
  2. **HR-Bench OCR** (`DreamMr/HR-Bench`, 4K & 8K splits)
     - Evaluates the OCR subset of Fine-grained Single-instance Perception (FSP) on 4K & 8K images,
       both single-turn and multi-turn with VeriRead's `VisualToolExecutor` (`crop_zoom`, etc.).

Supports:
  - `--backend tinker` (Inkling-2-Mini base or any `tinker://...` sampler checkpoint)
  - `--backend fireworks` (Inkling-2-Small base or any Fireworks RL checkpoint)
  - `--backend openai` (any OpenAI-compatible VLM endpoint)

Usage:
    # Quick stratified OCRBench v2 (EN, 240 tasks) + HR-Bench OCR (4K) on Tinker Mini Base vs RL:
    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run examples/modal_eval_external.py \
        --benchmark both --backend tinker --eval-name mini-base-tools --ocrbench-max-samples 240

    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run examples/modal_eval_external.py \
        --benchmark both --backend tinker --eval-name mini-rl-tools \
        --checkpoint "tinker://.../sampler_weights/000050" --ocrbench-max-samples 240

    # Fireworks Inkling-2-Small checkpoint:
    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run examples/modal_eval_external.py \
        --benchmark both --backend fireworks --eval-name small-s75-tools \
        --checkpoint "visheratin/run-.../vr-fw-state-step-75" --ocrbench-max-samples 240
"""
from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

import modal

APP_NAME = "veriread-external-eval"
FW_SECRET_NAME = "ocr-rl-fireworks-secret"
TINKER_SECRET_NAME = "ocr-rl-tinker-secrets"
DATA_VOLUME_NAME = "ocr-rl-data"
RUNS_VOLUME_NAME = "ocr-rl-runs"

_LOCAL_PKG_DIR = Path(__file__).resolve().parents[1]

app = modal.App(APP_NAME)
data_vol = modal.Volume.from_name(DATA_VOLUME_NAME, create_if_missing=True)
runs_vol = modal.Volume.from_name(RUNS_VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "libgl1", "libglib2.0-0", "libxml2-dev", "libxslt1-dev")
    .pip_install(
        "torch>=2.10.0",
        extra_index_url="https://download.pytorch.org/whl/cpu",
    )
    .pip_install(
        "datasets>=2.20.0",
        "pyarrow>=16.0.0",
        "pillow>=10.0.0",
        "numpy",
        "pandas",
        "tqdm",
        "lxml",
        "lynxteds",
        "rapidfuzz",
        "jellyfish",
        "nltk",
        "sympy",
        "pymupdf",
        "rdkit",
        "jieba",
        "editdistance",
        "python-Levenshtein",
        "apted",
        "zss",
        "shapely",
        "Polygon3",
        "openai>=1.30.0",
        "fireworks-ai[training]>=1.2.43",
        "tinker",
        "tinker-cookbook",
        "tml-renderers",
        "transformers>=4.45.0",
        "huggingface_hub>=0.24.0",
    )
    .run_commands(
        "git clone --depth 1 https://github.com/Yuliang-Liu/MultimodalOCR.git /opt/MultimodalOCR",
        "git clone --depth 1 https://github.com/fw-ai-external/cookbook.git /opt/fw_cookbook",
        "python3 -c \"import nltk; nltk.download('punkt', quiet=True); nltk.download('punkt_tab', quiet=True); nltk.download('wordnet', quiet=True)\"",
    )
    .env({
        "PYTHONPATH": "/opt/veriread:/opt/fw_cookbook",
        "HF_HOME": "/data/hf_cache",
    })
    .add_local_dir(str(_LOCAL_PKG_DIR), remote_path="/opt/veriread")
)

secrets = [
    modal.Secret.from_name(FW_SECRET_NAME),
    modal.Secret.from_name(TINKER_SECRET_NAME),
]

# ---------------------------------------------------------------------------
# Pure helper utilities (unit-testable offline without Modal/HF)
# ---------------------------------------------------------------------------

_HRBENCH_OCR_PATTERNS = re.compile(
    r"\b("
    r"text|word|words|letter|letters|read|reads|written|write|writes|printed|say|says|saying|"
    r"sign|signboard|billboard|banner|poster|placard|label|tag|logo|brand|slogan|caption|title|"
    r"license\s+plate|number\s+plate|plate\s+number|phone\s+number|flight\s+number|room\s+number|"
    r"street\s+name|road\s+name|shop\s+name|store\s+name|restaurant\s+name|building\s+name|"
    r"price|cost|date|time\s+shown|clock|code|zipcode|zip\s+code|website|url|email|headline|"
    r"subtitle|menu|receipt|ticket|invoice|serial|model\s+number|address|inscription|graffiti|"
    r"spelled|spelling|acronym|abbreviation|initial|initials|digits?|numeral"
    r")\b",
    re.IGNORECASE,
)


def is_hrbench_ocr_row(row: dict[str, Any]) -> bool:
    """Identify OCR questions in HR-Bench (explicit category match or FSP OCR question pattern)."""
    cat = str(row.get("category") or "").strip().lower()
    if "ocr" in cat:
        return True
    # HR-Bench FSP ("single") includes attribute recognition, OCR, and visual prompting.
    if cat in ("single", "fsp", ""):
        q = str(row.get("question") or "")
        if _HRBENCH_OCR_PATTERNS.search(q):
            return True
    return False


def format_hrbench_prompt(row: dict[str, Any]) -> str:
    """Format an HR-Bench 4-way multiple-choice question cleanly."""
    q = str(row["question"]).strip()
    opts = [f"{k}. {row[k]}" for k in ("A", "B", "C", "D") if row.get(k) is not None]
    return (
        f"{q}\n\n"
        + "\n".join(opts)
        + "\n\nAnswer with ONLY the single option letter (A, B, C, or D)."
    )


def extract_mcq_letter(text: str, options: dict[str, str] | None = None) -> str:
    """Extract A/B/C/D from a model response robustly."""
    if not text:
        return ""
    s = text.strip()
    # Strip markdown bold/code fences
    s_clean = re.sub(r"[`*_\[\]()]", " ", s).strip()
    # Exact single letter
    m = re.fullmatch(r"([A-Da-d])\.?", s_clean)
    if m:
        return m.group(1).upper()
    # Common explicit patterns: "Answer: B", "option C", "(D)"
    for pat in (
        r"(?:final\s+answer|answer|option|choice)\s*(?:is|:|=)\s*([A-Da-d])\b",
        r"^\s*([A-Da-d])\s*[\.\):\-]\s",
        r"\b([A-Da-d])\s*$",
    ):
        m = re.search(pat, s_clean, re.IGNORECASE)
        if m:
            return m.group(1).upper()
    # Fallback: match option text verbatim if unique
    if options:
        sl = s.lower()
        hits = [k for k, v in options.items() if v and str(v).strip().lower() in sl]
        if len(hits) == 1:
            return hits[0].upper()
    return ""


def normalize_ocrbench_v2_record(row: dict[str, Any], predict: str) -> dict[str, Any]:
    """Build a record compatible with official `MultimodalOCR/OCRBench_v2_2/eval_scripts/eval.py`."""
    ans = row.get("answer")
    if ans is None:
        ans = row.get("answers")
    if isinstance(ans, str):
        # Some HF exports store JSON-encoded list strings
        s = ans.strip()
        if s.startswith("[") and s.endswith("]"):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, list):
                    ans = parsed
            except Exception:
                pass
    if not isinstance(ans, (list, dict)):
        ans = [str(ans or "")]

    def _clean_sentinel(val: Any, sentinel: str) -> Any:
        if val is None:
            return sentinel
        if isinstance(val, str) and val.strip() in ("", "None", "null", "nan"):
            return sentinel
        return val

    idx_val = row.get("index") if row.get("index") is not None else row.get("id", 0)
    cat_val = row.get("category") or row.get("type") or ""
    return {
        "index": str(idx_val),
        "image_path": str(row.get("image_path") or ""),
        "question": str(row.get("question") or ""),
        "answer": ans,
        "category": str(cat_val),
        "eval": _clean_sentinel(row.get("eval"), "without eval"),
        "bbox": _clean_sentinel(row.get("bbox"), "without bbox"),
        "content": _clean_sentinel(row.get("content"), "without content"),
        "split": str(row.get("split") or "public"),
        "predict": str(predict or ""),
    }


def stratified_sample_indices(
    types: list[str],
    max_samples: int,
    seed: int = 42,
) -> list[int]:
    """Deterministically sample up to `max_samples` indices stratified across task types."""
    if max_samples <= 0 or max_samples >= len(types):
        return list(range(len(types)))
    rng = random.Random(seed)
    by_type: dict[str, list[int]] = defaultdict(list)
    for i, t in enumerate(types):
        by_type[t].append(i)
    for idxs in by_type.values():
        rng.shuffle(idxs)
    keys = sorted(by_type.keys())
    selected: list[int] = []
    pos = {k: 0 for k in keys}
    while len(selected) < max_samples:
        progressed = False
        for k in keys:
            if len(selected) >= max_samples:
                break
            if pos[k] < len(by_type[k]):
                selected.append(by_type[k][pos[k]])
                pos[k] += 1
                progressed = True
        if not progressed:
            break
    selected.sort()
    return selected


# ---------------------------------------------------------------------------
# Multi-turn visual-tool + single-turn inference engine
# ---------------------------------------------------------------------------

def _pil_to_data_url(im: Any, max_side: int = 1600) -> str:
    from PIL import Image

    work = im.convert("RGB")
    if max(work.size) > max_side:
        work = work.copy()
        work.thumbnail((max_side, max_side), Image.LANCZOS)
    buf = io.BytesIO()
    work.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _resize_pil(im: Any, max_side: int = 1600) -> Any:
    from PIL import Image

    work = im.convert("RGB")
    if max(work.size) > max_side:
        work = work.copy()
        work.thumbnail((max_side, max_side), Image.LANCZOS)
    return work


def _delete_fw_session(api_key: str, session_name: str | None) -> None:
    if not session_name or not session_name.startswith("accounts/"):
        return
    req = urllib.request.Request(
        f"https://api.fireworks.ai/v1/{session_name}",
        method="DELETE",
        headers={"Authorization": f"Bearer {api_key}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            print(f"[cleanup] DELETE {session_name} -> HTTP {resp.status}", flush=True)
    except Exception as exc:
        print(f"[cleanup] DELETE {session_name} failed: {exc}", flush=True)


async def _run_single_item_tinker(
    image_pil: Any,
    prompt_text: str,
    *,
    sampling_client: Any,
    renderer: Any,
    enable_tools: bool,
    max_turns: int,
    max_tool_calls: int,
    max_tokens: int,
    max_image_side: int,
    temperature: float,
) -> dict[str, Any]:
    import tinker
    from veriread.adapters.tinker_adapter import (
        _extract_text_content,
        _extract_tinker_tool_calls,
        _tinker_tool_specs,
    )
    from veriread.tools import TOOL_SYSTEM_PROMPT, VisualToolExecutor

    sys_prompt = (
        TOOL_SYSTEM_PROMPT
        if enable_tools
        else "You are a precise OCR and visual document analysis engine. Follow the user's instructions and output format strictly."
    )
    if enable_tools and hasattr(renderer, "create_conversation_prefix_with_tools"):
        prefix = list(renderer.create_conversation_prefix_with_tools(_tinker_tool_specs(), sys_prompt))
    else:
        prefix = [{"role": "system", "content": sys_prompt}]

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
        tmp_path = tf.name
        image_pil.convert("RGB").save(tmp_path, format="PNG")

    try:
        ex = VisualToolExecutor(tmp_path) if enable_tools else None
        init_img = _resize_pil(image_pil, max_image_side)
        messages: list[dict[str, Any]] = prefix + [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": init_img},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]
        stop_seqs = renderer.get_stop_sequences()
        tool_calls_used = 0
        turns_used = 0
        final_answer = ""

        for turn in range(1, (max_turns if enable_tools else 1) + 1):
            turns_used = turn
            model_input = renderer.build_generation_prompt(messages)
            params = tinker.SamplingParams(
                max_tokens=max_tokens,
                temperature=temperature,
                stop=stop_seqs,
            )
            resp = await sampling_client.sample_async(prompt=model_input, num_samples=1, sampling_params=params)
            seq = resp.sequences[0]
            parsed_msg, _ = renderer.parse_response(seq.tokens)
            messages.append(parsed_msg)

            tcs = _extract_tinker_tool_calls(parsed_msg) if enable_tools else []
            budget_rem = max(0, max_tool_calls - tool_calls_used)
            if tcs and ex is not None and turn < max_turns and budget_rem > 0:
                allowed = tcs[: min(3, budget_rem)]
                skipped = tcs[len(allowed) :]
                for tc in allowed:
                    res = await asyncio.to_thread(ex.execute, tc, turn, False)
                    tool_calls_used += 1
                    parts: list[dict[str, Any]] = [{"type": "text", "text": res.message}]
                    if res.ok:
                        parts.append({"type": "image", "image": _resize_pil(ex._current, max_image_side)})
                    tmsg: dict[str, Any] = {"role": "tool", "name": tc.name, "content": parts}
                    if tc.call_id:
                        tmsg["tool_call_id"] = tc.call_id
                    messages.append(tmsg)
                has_native_tcs = bool(parsed_msg.get("tool_calls"))
                for tc in skipped:
                    if tc.call_id or has_native_tcs:
                        smsg: dict[str, Any] = {
                            "role": "tool",
                            "name": tc.name,
                            "content": [{"type": "text", "text": "Skipped (tool call cap reached)."}],
                        }
                        if tc.call_id:
                            smsg["tool_call_id"] = tc.call_id
                        messages.append(smsg)
                if turn >= max_turns - 1 or tool_calls_used >= max_tool_calls:
                    messages.append({
                        "role": "user",
                        "content": "FINAL TURN: Tool calls are now disabled. Return ONLY your final answer in the exact requested format.",
                    })
                continue

            final_answer = _extract_text_content(parsed_msg)
            break

        return {
            "answer": final_answer,
            "tool_calls_used": tool_calls_used,
            "turns_used": turns_used,
        }
    finally:
        try:
            os.unlink(tmp_path)
        except Exception:
            pass


async def _run_single_item_fireworks(
    image_pil: Any,
    prompt_text: str,
    *,
    sampler_client: Any,
    renderer: Any,
    tokenizer: Any,
    enable_tools: bool,
    max_turns: int,
    max_tool_calls: int,
    max_tokens: int,
    max_image_side: int,
    temperature: float,
) -> dict[str, Any]:
    from training.utils.rl.rollout.renderer import build_multimodal_completions_prompt_token_ids
    from veriread.adapters.fireworks_adapter import (
        _extract_text,
        _extract_tool_calls,
        _fireworks_tool_specs,
    )
    from veriread.tools import TOOL_SYSTEM_PROMPT, VisualToolExecutor

    sys_prompt = (
        TOOL_SYSTEM_PROMPT
        if enable_tools
        else "You are a precise OCR and visual document analysis engine. Follow the user's instructions and output format strictly."
    )
    if enable_tools and hasattr(renderer, "create_conversation_prefix_with_tools"):
        prefix = list(renderer.create_conversation_prefix_with_tools(_fireworks_tool_specs(), sys_prompt))
    else:
        prefix = [{"role": "system", "content": sys_prompt}]

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
        tmp_path = tf.name
        image_pil.convert("RGB").save(tmp_path, format="PNG")

    try:
        ex = VisualToolExecutor(tmp_path) if enable_tools else None
        init_url = _pil_to_data_url(image_pil, max_image_side)
        messages: list[dict[str, Any]] = prefix + [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": init_url},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]
        stop_ids = renderer.get_stop_sequences()
        stop_strings = [
            tokenizer.decode([s], skip_special_tokens=False) if isinstance(s, int) else str(s)
            for s in stop_ids
        ]
        tool_calls_used = 0
        turns_used = 0
        final_answer = ""

        for turn in range(1, (max_turns if enable_tools else 1) + 1):
            turns_used = turn
            model_input = renderer.build_generation_prompt(messages)
            prompt_ids, images = build_multimodal_completions_prompt_token_ids(
                messages, model_input, tokenizer, renderer=renderer
            )
            completions = await sampler_client.sample_with_prompt_tokens(
                prompt_ids,
                n=1,
                stop=stop_strings,
                images=images,
                logprobs=False,
                return_token_ids=True,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            if not completions:
                break
            comp = completions[0]
            out_tokens = [int(t) for t in comp.full_tokens][int(comp.prompt_len):]
            if not out_tokens:
                break
            parsed_msg, _ = renderer.parse_response(out_tokens)
            messages.append(parsed_msg)

            tcs = _extract_tool_calls(parsed_msg) if enable_tools else []
            budget_rem = max(0, max_tool_calls - tool_calls_used)
            if tcs and ex is not None and turn < max_turns and budget_rem > 0:
                allowed = tcs[: min(3, budget_rem)]
                skipped = tcs[len(allowed) :]
                for tc in allowed:
                    res = await asyncio.to_thread(ex.execute, tc, turn, False)
                    tool_calls_used += 1
                    parts: list[dict[str, Any]] = [{"type": "text", "text": res.message}]
                    if res.ok:
                        parts.append({"type": "image", "image": _pil_to_data_url(ex._current, max_image_side)})
                    tmsg: dict[str, Any] = {"role": "tool", "name": tc.name, "content": parts}
                    if tc.call_id:
                        tmsg["tool_call_id"] = tc.call_id
                    messages.append(tmsg)
                has_native_tcs = bool(parsed_msg.get("tool_calls"))
                for tc in skipped:
                    if tc.call_id or has_native_tcs:
                        smsg: dict[str, Any] = {
                            "role": "tool",
                            "name": tc.name,
                            "content": [{"type": "text", "text": "Skipped (tool call cap reached)."}],
                        }
                        if tc.call_id:
                            smsg["tool_call_id"] = tc.call_id
                        messages.append(smsg)
                if turn >= max_turns - 1 or tool_calls_used >= max_tool_calls:
                    messages.append({
                        "role": "user",
                        "content": "FINAL TURN: Tool calls are now disabled. Return ONLY your final answer in the exact requested format.",
                    })
                continue

            final_answer = _extract_text(parsed_msg)
            break

        return {
            "answer": final_answer,
            "tool_calls_used": tool_calls_used,
            "turns_used": turns_used,
        }
    finally:
        try:
            os.unlink(tmp_path)
        except Exception:
            pass


async def _run_single_item_openai(
    image_pil: Any,
    prompt_text: str,
    *,
    api_url: str,
    api_key: str,
    model_name: str,
    enable_tools: bool,
    max_turns: int,
    max_tool_calls: int,
    max_tokens: int,
    max_image_side: int,
    temperature: float,
) -> dict[str, Any]:
    from veriread.tools import TOOL_SCHEMAS, TOOL_SYSTEM_PROMPT, VisualToolExecutor, parse_tool_calls

    sys_prompt = (
        TOOL_SYSTEM_PROMPT
        if enable_tools
        else "You are a precise OCR and visual document analysis engine. Follow the user's instructions and output format strictly."
    )

    def _post_chat(payload: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(
            api_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
        )
        with urllib.request.urlopen(req, timeout=180) as resp:
            return json.loads(resp.read())

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
        tmp_path = tf.name
        image_pil.convert("RGB").save(tmp_path, format="PNG")

    try:
        ex = VisualToolExecutor(tmp_path) if enable_tools else None
        init_url = _pil_to_data_url(image_pil, max_image_side)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": sys_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt_text},
                    {"type": "image_url", "image_url": {"url": init_url}},
                ],
            },
        ]
        tool_calls_used = 0
        turns_used = 0
        final_answer = ""

        for turn in range(1, (max_turns if enable_tools else 1) + 1):
            turns_used = turn
            budget_rem = max(0, max_tool_calls - tool_calls_used)
            payload: dict[str, Any] = {
                "model": model_name,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
            if enable_tools and turn < max_turns and budget_rem > 0:
                payload["tools"] = TOOL_SCHEMAS
                payload["tool_choice"] = "auto"

            resp = await asyncio.to_thread(_post_chat, payload)
            msg = (resp.get("choices") or [{}])[0].get("message") or {}
            messages.append(msg)

            tcs = parse_tool_calls(msg) if enable_tools else []
            if tcs and ex is not None and turn < max_turns and budget_rem > 0:
                allowed = tcs[: min(3, budget_rem)]
                skipped = tcs[len(allowed) :]
                has_native_tcs = bool(msg.get("tool_calls"))
                tool_imgs: list[str] = []
                tool_summaries: list[str] = []
                for tc in allowed:
                    res = await asyncio.to_thread(ex.execute, tc, turn, False)
                    tool_calls_used += 1
                    tool_summaries.append(res.message)
                    if res.ok:
                        tool_imgs.append(_pil_to_data_url(ex._current, max_image_side))
                    if tc.call_id or has_native_tcs:
                        messages.append({
                            "role": "tool",
                            "tool_call_id": str(tc.call_id or ""),
                            "content": res.message,
                        })
                for tc in skipped:
                    if tc.call_id or has_native_tcs:
                        messages.append({
                            "role": "tool",
                            "tool_call_id": str(tc.call_id or ""),
                            "content": "Skipped (tool call cap reached).",
                        })

                is_final_turn = turn >= max_turns - 1 or tool_calls_used >= max_tool_calls
                note_lines = list(tool_summaries)
                if is_final_turn:
                    note_lines.append(
                        "FINAL TURN: Tool calls are now disabled. Return ONLY your final answer in the exact requested format."
                    )
                else:
                    note_lines.append("Inspect the updated view(s) and continue, or output your final answer now.")
                user_parts: list[dict[str, Any]] = [{"type": "text", "text": "\n".join(note_lines).strip()}]
                for u in tool_imgs:
                    user_parts.append({"type": "image_url", "image_url": {"url": u}})
                messages.append({"role": "user", "content": user_parts})
                continue

            raw_content = msg.get("content")
            if isinstance(raw_content, list):
                final_answer = "\n".join(
                    str(p.get("text") or "") for p in raw_content if isinstance(p, dict) and p.get("type") == "text"
                ).strip()
            else:
                final_answer = str(raw_content or "").strip()
            break

        return {
            "answer": final_answer,
            "tool_calls_used": tool_calls_used,
            "turns_used": turns_used,
        }
    finally:
        try:
            os.unlink(tmp_path)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Modal evaluation function
# ---------------------------------------------------------------------------

@app.function(
    image=image,
    cpu=8.0,
    memory=24576,
    timeout=43200,
    volumes={"/data": data_vol, "/runs": runs_vol},
    secrets=secrets,
)
def run_external_eval(
    benchmark: str = "both",
    eval_name: str = "external-eval",
    backend: str = "tinker",
    model_name: str = "",
    checkpoint: str = "",
    training_tier: str = "free",
    enable_tools: bool = True,
    max_turns: int = 9,
    max_tool_calls: int = 8,
    max_tokens: int = 16384,
    max_image_side: int = 1600,
    temperature: float = 0.0,
    thinking_effort: float = 0.9,
    concurrency: int = 16,
    ocrbench_lang: str = "en",
    ocrbench_max_samples: int = 240,
    hrbench_splits: str = "4k,8k",
    hrbench_cycles: int = 1,
    openai_base_url: str = "",
    openai_api_key: str = "",
    llm_judge_base_url: str = "",
    llm_judge_model: str = "Qwen3.5-9B",
    llm_judge_api_key: str = "",
    offline: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Run OCRBench v2 / v2.2 and/or HR-Bench OCR on a Tinker, Fireworks, or OpenAI-compatible model/checkpoint."""
    for p in ("/opt/veriread", "/opt/fw_cookbook"):
        if p not in sys.path:
            sys.path.insert(0, p)

    from datasets import load_dataset
    from PIL import Image

    out_dir = Path(f"/runs/external_evals/{eval_name}")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "eval_name": eval_name,
        "benchmark": benchmark,
        "backend": backend,
        "model_name": model_name,
        "checkpoint": checkpoint,
        "enable_tools": enable_tools,
        "max_turns": max_turns,
        "max_tool_calls": max_tool_calls,
        "max_tokens": max_tokens,
    }

    # --- Initialize backend client ---
    tinker_client = None
    tinker_renderer = None
    fw_sampler = None
    fw_renderer = None
    fw_session_name = None
    fw_sampling_client = None
    fw_tokenizer = None
    fw_api_key = os.environ.get("FIREWORKS_API_KEY", "")
    oai_url = ""
    oai_key = ""
    oai_model = ""

    if backend == "tinker":
        import tinker
        from veriread.adapters.tinker_adapter import build_tinker_renderer

        mname = model_name or "thinkingmachines/Inkling-2-Mini:peft:65536:free"
        summary["model_name"] = mname
        tinker_renderer = build_tinker_renderer(mname, thinking_effort=thinking_effort)
        sc = tinker.ServiceClient()
        if checkpoint:
            tinker_client = sc.create_sampling_client(model_path=checkpoint)
        else:
            tinker_client = sc.create_sampling_client(base_model=mname)
        print(f"[ext-eval] Tinker sampling client ready (model={mname}, ckpt={checkpoint or 'BASE'})", flush=True)
    elif backend == "fireworks":
        from fireworks.training.sdk import FiretitanServiceClient
        from training.utils.supervised import build_renderer, load_tokenizer

        mname = model_name or "accounts/fireworks/models/inkling-2-small"
        summary["model_name"] = mname
        tok_id = "thinkingmachines/Inkling-2-Small"
        fw_tokenizer = load_tokenizer(tok_id, None, base_model=mname)
        fw_renderer = build_renderer(fw_tokenizer, tok_id, "inkling2", base_model=mname)
        svc = FiretitanServiceClient(
            api_key=fw_api_key,
            base_url="https://api.fireworks.ai/training/v1/serverless",
        )
        tc = svc.create_lora_training_client(
            base_model=mname,
            rank=32,
            training_tier=training_tier,
        )
        fw_session_name = svc.training_session_name
        if checkpoint:
            tc.load_state_with_optimizer(checkpoint).result()
            snap_name = "ext-eval-ckpt"
        else:
            snap_name = "ext-eval-base"
        snapshot = tc.save_weights_for_sampler(snap_name).result().path
        fw_sampling_client = svc.create_sampling_client(model_path=snapshot, tokenizer=fw_tokenizer)
        fw_sampler = fw_sampling_client.deployment_sampler
        print(f"[ext-eval] Fireworks sampling client ready (model={mname}, ckpt={checkpoint or 'BASE'}, session={fw_session_name})", flush=True)
    elif backend == "openai":
        oai_model = model_name or "gpt-4o"
        summary["model_name"] = oai_model
        raw_url = (openai_base_url or os.environ.get("OPENAI_BASE_URL") or "").strip()
        if not raw_url:
            if os.environ.get("OPENROUTER_API_KEY") and not (openai_api_key or os.environ.get("OPENAI_API_KEY")):
                raw_url = "https://openrouter.ai/api/v1/chat/completions"
            else:
                raw_url = "https://api.openai.com/v1/chat/completions"
        oai_url = raw_url if raw_url.endswith("/chat/completions") else f"{raw_url.rstrip('/')}/chat/completions"
        oai_key = (
            openai_api_key
            or os.environ.get("OPENAI_API_KEY")
            or os.environ.get("OPENROUTER_API_KEY")
            or "EMPTY"
        )
        print(f"[ext-eval] OpenAI-compatible client ready (model={oai_model}, url={oai_url})", flush=True)
    else:
        raise ValueError(f"Unsupported backend {backend!r}; expected 'tinker', 'fireworks', or 'openai'")

    async def _infer_one(im: Any, prompt: str) -> dict[str, Any]:
        if backend == "tinker":
            return await _run_single_item_tinker(
                im,
                prompt,
                sampling_client=tinker_client,
                renderer=tinker_renderer,
                enable_tools=enable_tools,
                max_turns=max_turns,
                max_tool_calls=max_tool_calls,
                max_tokens=max_tokens,
                max_image_side=max_image_side,
                temperature=temperature,
            )
        if backend == "openai":
            return await _run_single_item_openai(
                im,
                prompt,
                api_url=oai_url,
                api_key=oai_key,
                model_name=oai_model,
                enable_tools=enable_tools,
                max_turns=max_turns,
                max_tool_calls=max_tool_calls,
                max_tokens=max_tokens,
                max_image_side=max_image_side,
                temperature=temperature,
            )
        return await _run_single_item_fireworks(
            im,
            prompt,
            sampler_client=fw_sampler,
            renderer=fw_renderer,
            tokenizer=fw_tokenizer,
            enable_tools=enable_tools,
            max_turns=max_turns,
            max_tool_calls=max_tool_calls,
            max_tokens=max_tokens,
            max_image_side=max_image_side,
            temperature=temperature,
        )

    async def _run_batch(items: list[tuple[Any, str]]) -> list[dict[str, Any]]:
        sem = asyncio.Semaphore(max(1, concurrency))
        results: list[dict[str, Any] | None] = [None] * len(items)
        done = 0
        t0 = time.time()

        async def _worker(idx: int, im: Any, prompt: str) -> None:
            nonlocal done
            async with sem:
                try:
                    results[idx] = await _infer_one(im, prompt)
                except Exception as exc:
                    results[idx] = {"answer": "", "tool_calls_used": 0, "turns_used": 0, "error": str(exc)}
                done += 1
                if done % 25 == 0 or done == len(items):
                    print(f"[ext-eval] Progress: {done}/{len(items)} ({time.time() - t0:.1f}s)", flush=True)

        await asyncio.gather(*(_worker(i, im, pr) for i, (im, pr) in enumerate(items)))
        return [r or {"answer": "", "tool_calls_used": 0, "turns_used": 0} for r in results]

    try:
        # ------------------------------------------------------------------
        # 1. HR-Bench OCR (4K / 8K)
        # ------------------------------------------------------------------
        if benchmark in ("hrbench_ocr", "both"):
            hr_results: dict[str, Any] = {}
            for sp_tag in [s.strip() for s in hrbench_splits.split(",") if s.strip()]:
                split_name = f"hrbench_{sp_tag}"
                print(f"[ext-eval] Loading DreamMr/HR-Bench split={split_name}...", flush=True)
                ds = load_dataset("DreamMr/HR-Bench", "hrbench_version_split", split=split_name)
                ocr_rows: list[dict[str, Any]] = []
                seen_q: dict[str, int] = defaultdict(int)
                for row in ds:
                    if not is_hrbench_ocr_row(row):
                        continue
                    q_key = str(row.get("question") or "").strip()
                    if hrbench_cycles > 0 and seen_q[q_key] >= hrbench_cycles:
                        continue
                    seen_q[q_key] += 1
                    ocr_rows.append(dict(row))
                print(f"[ext-eval] HR-Bench {sp_tag}: selected {len(ocr_rows)} OCR rows (cycles={hrbench_cycles})", flush=True)

                batch_inputs: list[tuple[Any, str]] = []
                for r in ocr_rows:
                    raw_img = r["image"]
                    if isinstance(raw_img, str):
                        im = Image.open(io.BytesIO(base64.b64decode(raw_img))).convert("RGB")
                    else:
                        im = raw_img.convert("RGB")
                    batch_inputs.append((im, format_hrbench_prompt(r)))

                outs = asyncio.run(_run_batch(batch_inputs))
                correct = 0
                tool_sum = 0
                recs = []
                for r, o in zip(ocr_rows, outs):
                    opts = {k: str(r.get(k) or "") for k in ("A", "B", "C", "D")}
                    pred_letter = extract_mcq_letter(o["answer"], opts)
                    gt_letter = str(r.get("answer") or "").strip().upper()
                    is_ok = (pred_letter == gt_letter) and bool(gt_letter)
                    correct += int(is_ok)
                    tool_sum += int(o.get("tool_calls_used", 0))
                    recs.append({
                        "index": r.get("index"),
                        "category": r.get("category"),
                        "cycle_category": r.get("cycle_category"),
                        "question": r.get("question"),
                        "gt": gt_letter,
                        "pred": pred_letter,
                        "raw_answer": o["answer"],
                        "correct": is_ok,
                        "tool_calls_used": o.get("tool_calls_used", 0),
                        "error": o.get("error"),
                    })
                acc = correct / max(1, len(recs))
                (out_dir / f"hrbench_ocr_{sp_tag}.jsonl").write_text(
                    "\n".join(json.dumps(x, ensure_ascii=False) for x in recs) + "\n",
                    encoding="utf-8",
                )
                hr_results[sp_tag] = {
                    "n": len(recs),
                    "correct": correct,
                    "accuracy": round(acc, 4),
                    "mean_tools": round(tool_sum / max(1, len(recs)), 2),
                }
                print(f"[ext-eval] HR-Bench OCR ({sp_tag}): {correct}/{len(recs)} = {acc:.4f} (mean_tools={hr_results[sp_tag]['mean_tools']})", flush=True)
            summary["hrbench_ocr"] = hr_results
            runs_vol.commit()

        # ------------------------------------------------------------------
        # 2. OCRBench v2.2 (ling99/OCRBench_v2_2 + official OCRBench_v2_2 eval_scripts)
        # ------------------------------------------------------------------
        if benchmark in ("ocrbench_v2", "ocrbench_v2_2", "both"):
            import zipfile
            from huggingface_hub import hf_hub_download
            from PIL import Image

            print(f"[ext-eval] Loading ling99/OCRBench_v2_2 (lang={ocrbench_lang}, max_samples={ocrbench_max_samples})...", flush=True)
            v22_cache = Path("/tmp/OCRBench_v2_2")
            marker = v22_cache / ".extracted_ok"
            if not marker.exists():
                v22_cache.mkdir(parents=True, exist_ok=True)
                zip_path = hf_hub_download(
                    repo_id="ling99/OCRBench_v2_2",
                    repo_type="dataset",
                    filename="OCRBench_v2_2.zip",
                    token=os.environ.get("HF_TOKEN"),
                )
                print(f"[ext-eval] Extracting {zip_path} -> {v22_cache}...", flush=True)
                with zipfile.ZipFile(zip_path, "r") as zf:
                    zf.extractall(v22_cache)
                marker.write_text("ok", encoding="utf-8")

            # Locate JSON metadata inside extracted zip, falling back to official MultimodalOCR reference metadata
            json_cands = sorted(v22_cache.rglob("*.json"))
            meta_rows: list[dict[str, Any]] = []
            for jp in json_cands:
                try:
                    raw = json.loads(jp.read_text(encoding="utf-8"))
                    if isinstance(raw, list) and raw and isinstance(raw[0], dict) and "question" in raw[0]:
                        meta_rows = raw
                        print(f"[ext-eval] Loaded {len(meta_rows)} metadata rows from {jp}", flush=True)
                        break
                except Exception:
                    continue
            if not meta_rows:
                ref_jp = Path("/opt/MultimodalOCR/OCRBench_v2_2/example_pred/Qwen4-35B-A3B.json")
                raw = json.loads(ref_jp.read_text(encoding="utf-8"))
                meta_rows = [{k: v for k, v in r.items() if k != "predict"} for r in raw]
                print(f"[ext-eval] Loaded {len(meta_rows)} metadata rows from official MultimodalOCR reference", flush=True)

            # Find base directory containing EN_part / CN_part images
            img_base = v22_cache
            for cand in [v22_cache, v22_cache / "OCRBench_v2_2"]:
                if (cand / "EN_part").exists() or (cand / "CN_part").exists():
                    img_base = cand
                    break

            filtered_idxs: list[int] = []
            filtered_types: list[str] = []
            for i, row in enumerate(meta_rows):
                ts = str(row.get("category") or row.get("type") or "")
                if ocrbench_lang == "en" and not ts.endswith(" en"):
                    continue
                if ocrbench_lang == "cn" and not ts.endswith(" cn"):
                    continue
                filtered_idxs.append(i)
                filtered_types.append(ts)

            chosen_rel = stratified_sample_indices(filtered_types, ocrbench_max_samples, seed=seed)
            chosen_idxs = [filtered_idxs[i] for i in chosen_rel]
            print(f"[ext-eval] OCRBench v2.2: evaluating {len(chosen_idxs)} / {len(filtered_idxs)} tasks (img_base={img_base})", flush=True)

            sub_rows = [meta_rows[i] for i in chosen_idxs]
            batch_inputs: list[tuple[Any, str]] = []
            for r in sub_rows:
                rel_p = str(r.get("image_path") or "").lstrip("/")
                im_p = img_base / rel_p
                if not im_p.exists():
                    # Try searching one level deeper if zip wrapped inside a subfolder
                    hits = list(v22_cache.glob(f"*/{rel_p}"))
                    if hits:
                        im_p = hits[0]
                with Image.open(im_p) as pil_im:
                    batch_inputs.append((pil_im.convert("RGB"), str(r["question"])))
            outs = asyncio.run(_run_batch(batch_inputs))

            pred_records = [normalize_ocrbench_v2_record(r, o["answer"]) for r, o in zip(sub_rows, outs)]
            pred_path = out_dir / "ocrbench_v2_2_preds.json"
            scored_path = out_dir / "ocrbench_v2_2_scored.json"
            summary_json_path = out_dir / "ocrbench_v2_2_summary.json"
            pred_path.write_text(json.dumps(pred_records, ensure_ascii=False, indent=2), encoding="utf-8")

            # Score using official Yuliang-Liu/MultimodalOCR OCRBench_v2_2 eval_scripts
            v22_dir = "/opt/MultimodalOCR/OCRBench_v2_2"
            eval_env = dict(os.environ)
            eval_cmd = [
                sys.executable, "-B", f"{v22_dir}/eval_scripts/eval.py",
                "--input_path", str(pred_path),
                "--output_path", str(scored_path),
                "--workers", "8",
            ]
            use_llm_judge = bool(llm_judge_base_url) and not offline
            if use_llm_judge:
                eval_env["LLM_JUDGE_BASE_URL"] = llm_judge_base_url
                eval_env["LLM_JUDGE_MODEL"] = llm_judge_model
                eval_env["LLM_JUDGE_API_KEY"] = llm_judge_api_key or "EMPTY"
                eval_cmd.extend(["--llm_concurrency", "8"])
            else:
                eval_cmd.append("--offline")
            subprocess.run(eval_cmd, cwd=v22_dir, env=eval_env, check=True)

            score_proc = subprocess.run(
                [
                    sys.executable, "-B", f"{v22_dir}/eval_scripts/get_score.py",
                    "--json_file", str(scored_path),
                    "--output_json", str(summary_json_path),
                    "--weighting", "task",
                ],
                cwd=v22_dir,
                capture_output=True,
                text=True,
                check=True,
            )
            print("[ext-eval] Official OCRBench v2.2 get_score.py output:\n" + score_proc.stdout, flush=True)

            official_summary = json.loads(summary_json_path.read_text(encoding="utf-8")) if summary_json_path.exists() else {}
            mean_tools = round(sum(o.get("tool_calls_used", 0) for o in outs) / max(1, len(outs)), 2)

            summary["ocrbench_v2_2"] = {
                "n": len(pred_records),
                "lang": ocrbench_lang,
                "offline_judge": not use_llm_judge,
                "llm_judge_model": llm_judge_model if use_llm_judge else None,
                "official_summary": official_summary,
                "mean_tools": mean_tools,
                "official_stdout": score_proc.stdout,
            }

        (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        runs_vol.commit()
        return summary
    finally:
        if fw_sampling_client is not None:
            try:
                fw_sampling_client.close()
            except Exception:
                pass
        _delete_fw_session(fw_api_key, fw_session_name)


@app.local_entrypoint()
def main(
    benchmark: str = "both",
    eval_name: str = "external-eval",
    backend: str = "tinker",
    model_name: str = "",
    checkpoint: str = "",
    training_tier: str = "free",
    enable_tools: bool = True,
    max_turns: int = 9,
    max_tool_calls: int = 8,
    max_tokens: int = 16384,
    temperature: float = 0.0,
    thinking_effort: float = 0.9,
    concurrency: int = 16,
    ocrbench_lang: str = "en",
    ocrbench_max_samples: int = 240,
    hrbench_splits: str = "4k,8k",
    hrbench_cycles: int = 1,
    openai_base_url: str = "",
    openai_api_key: str = "",
    llm_judge_base_url: str = "",
    llm_judge_model: str = "Qwen3.5-9B",
    llm_judge_api_key: str = "",
    offline: bool = False,
    seed: int = 42,
    detach: bool = False,
) -> None:
    kwargs = dict(
        benchmark=benchmark,
        eval_name=eval_name,
        backend=backend,
        model_name=model_name,
        checkpoint=checkpoint,
        training_tier=training_tier,
        enable_tools=enable_tools,
        max_turns=max_turns,
        max_tool_calls=max_tool_calls,
        max_tokens=max_tokens,
        temperature=temperature,
        thinking_effort=thinking_effort,
        concurrency=concurrency,
        ocrbench_lang=ocrbench_lang,
        ocrbench_max_samples=ocrbench_max_samples,
        hrbench_splits=hrbench_splits,
        hrbench_cycles=hrbench_cycles,
        openai_base_url=openai_base_url,
        openai_api_key=openai_api_key,
        llm_judge_base_url=llm_judge_base_url,
        llm_judge_model=llm_judge_model,
        llm_judge_api_key=llm_judge_api_key,
        offline=offline,
        seed=seed,
    )
    if detach:
        call = run_external_eval.spawn(**kwargs)
        print(f"Spawned detached external eval: {call.object_id}", flush=True)
        return
    res = run_external_eval.remote(**kwargs)
    print(json.dumps(res, indent=2, ensure_ascii=False))
