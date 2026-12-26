"""
Fireworks Serverless Training API adapter for VeriRead (`veriread`).

Connects VeriRead's multi-turn visual-tool OCR/VQA environment (`TaskGenerator`,
`VisualToolExecutor`, `RewardEngine`) to Fireworks' `async_rl_loop_serverless`
recipe (and `Inkling2Renderer` / VLM renderers) for GRPO RL training on
`accounts/fireworks/models/inkling-2-small` (including the free serverless tier).
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import random
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from PIL import Image

from veriread.dataset import OCRDataset
from veriread.env import load_eval_manifest
from veriread.rewards import RewardBreakdown, RewardEngine
from veriread.tasks import NegativeLinePool, TaskGenerator, TaskSpec
from veriread.tools import TOOL_SCHEMAS, TOOL_SYSTEM_PROMPT, ToolCall, VisualToolExecutor, parse_tool_calls

logger = logging.getLogger(__name__)
_TRANSCRIPT_LOCK = threading.Lock()


def _pil_to_png_data_url(im: Image.Image, max_side: int = 1600) -> str:
    work = im.convert("RGB")
    if max(work.size) > max_side:
        work = work.copy()
        work.thumbnail((max_side, max_side), Image.LANCZOS)
    buf = io.BytesIO()
    work.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _fireworks_tool_specs() -> list[dict[str, Any]]:
    """Convert VeriRead `TOOL_SCHEMAS` into Fireworks renderer `ToolSpec` dicts."""
    specs: list[dict[str, Any]] = []
    for entry in TOOL_SCHEMAS:
        fn = entry["function"]
        specs.append(
            {
                "name": fn["name"],
                "description": fn["description"],
                "parameters": fn["parameters"],
            }
        )
    return specs


def _extract_text(message: Mapping[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = [
            str(p.get("text") or "")
            for p in content
            if isinstance(p, Mapping) and p.get("type") == "text"
        ]
        return "\n".join(parts).strip()
    return str(content or "").strip()


def _extract_thinking(message: Mapping[str, Any]) -> str:
    rc = message.get("reasoning_content")
    if isinstance(rc, str) and rc:
        return rc
    content = message.get("content")
    if isinstance(content, list):
        parts = [
            str(p.get("thinking") or "")
            for p in content
            if isinstance(p, Mapping) and p.get("type") == "thinking"
        ]
        return "\n".join(parts).strip()
    return ""


def _extract_tool_calls(message: Mapping[str, Any]) -> list[ToolCall]:
    raw_tcs = message.get("tool_calls") or []
    calls: list[ToolCall] = []
    for tc in raw_tcs:
        if isinstance(tc, Mapping):
            fn = tc.get("function") or tc
            name = fn.get("name")
            args = fn.get("arguments") or {}
            call_id = tc.get("id")
        else:
            fn = getattr(tc, "function", tc)
            name = getattr(fn, "name", None)
            args = getattr(fn, "arguments", None) or {}
            call_id = getattr(tc, "id", None)
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                args = {}
        if not isinstance(args, dict):
            args = {}
        if name:
            calls.append(ToolCall(name=str(name), arguments=dict(args), call_id=call_id))
    if calls:
        return calls
    return parse_tool_calls(_extract_text(message))


def shape_training_reward(rb: RewardBreakdown, scale: float = 2.0) -> float:
    """Optional reward shaping matching VeriRead's Tinker adapter."""
    shaped = float(rb.total)
    if rb.format_reward >= 0.99 and rb.total >= 0.90:
        shaped += 0.25
    return float(shaped * scale)


@dataclass
class FireworksVeriReadConfig:
    renderer_name: str = "inkling2"
    max_turns: int = 5
    max_tool_calls: int = 4
    enable_tools: bool = True
    single_turn_prob: float = 0.30
    max_image_side: int = 1600
    max_prompt_tokens: int = 65536
    filter_truncated_rollouts: bool = False
    shape_reward: bool = False
    reward_scale: float = 2.0
    eval_temperature: float = 0.7
    eval_max_completion_tokens: int = 8192
    eval_transcript_log_path: str | None = None
    # When True, place tool output images in a follow-up user turn (required for Kimi K3;
    # Inkling 2 Small supports images directly in tool turns).
    tool_image_in_user_turn: bool = False


def build_veriread_train_rows(
    dataset: OCRDataset,
    *,
    num_rows: int = 8000,
    seed: int = 42,
    single_turn_prob: float = 0.30,
    task_complexity_start: float = 0.35,
    task_complexity_end: float = 0.85,
    task_complexity_std: float = 0.25,
    hard_task_prob: float = 0.20,
    image_complexity_start: float = 0.35,
    image_complexity_end: float = 0.95,
    negative_pool: NegativeLinePool | None = None,
) -> list[dict[str, Any]]:
    """Pre-generate a curriculum-ordered list of VeriRead `TaskSpec` row dicts for Fireworks RL."""
    rng = random.Random(seed)
    pool = negative_pool or NegativeLinePool(dataset)
    gen = TaskGenerator(dataset=dataset, negative_pool=pool, prompt_split="train")
    samples = list(dataset.samples)
    if not samples:
        raise ValueError("Training dataset is empty")

    # Sort by image complexity for smooth curriculum sampling
    by_img_c = sorted(samples, key=lambda s: float(getattr(s, "image_complexity", 0.5)))
    n_samples = len(by_img_c)

    rows: list[dict[str, Any]] = []
    for idx in range(num_rows):
        prog = idx / max(1, num_rows - 1)
        ic_cap = image_complexity_start + prog * (image_complexity_end - image_complexity_start)
        hi = max(1, int(round(n_samples * min(1.0, max(0.15, ic_cap)))))
        sample = by_img_c[rng.randrange(hi)]

        if rng.random() < hard_task_prob:
            tc = rng.uniform(0.75, 1.0)
        else:
            tc_mean = task_complexity_start + prog * (task_complexity_end - task_complexity_start)
            tc = min(1.0, max(0.0, rng.gauss(tc_mean, task_complexity_std)))

        task = gen.generate(sample, task_complexity=tc, rng=rng, prompt_split="train")
        single_turn = rng.random() < single_turn_prob
        rows.append(
            {
                "id": f"train-{idx:06d}-{task.task_id}",
                "task": task,
                "enable_tools": not single_turn,
            }
        )
    return rows


def build_veriread_eval_rows(
    eval_manifest_path: str | Path,
    *,
    max_rows: int | None = None,
) -> list[dict[str, Any]]:
    """Load frozen eval tasks from `eval_manifest_305.jsonl` into Fireworks row dicts."""
    tasks = load_eval_manifest(eval_manifest_path)
    if max_rows is not None:
        tasks = tasks[:max_rows]
    return [
        {
            "id": f"eval-{i:04d}-{t.task_id}",
            "task": t,
            "enable_tools": True,
        }
        for i, t in enumerate(tasks)
    ]


def _write_transcript(
    path_str: str | None,
    task: TaskSpec,
    final_answer: str,
    rb: RewardBreakdown,
    truncated: bool,
    turn_trace: list[dict[str, Any]],
) -> None:
    if not path_str:
        return
    try:
        rec = {
            "ts": round(time.time(), 2),
            "task_id": task.task_id,
            "sample_id": task.sample_id,
            "code": task.code,
            "task_type": task.task_type,
            "output_format": task.output_format,
            "task_complexity": round(task.task_complexity, 3),
            "image_complexity": round(task.image_complexity, 3),
            "image_transform": task.image_transform,
            "prompt": task.prompt,
            "target": task.target_text or json.dumps(task.target_vqa, ensure_ascii=False),
            "final_answer": final_answer,
            "truncated": truncated,
            "turns": turn_trace,
            "reward_breakdown": rb.to_dict(),
        }
        p = Path(path_str)
        p.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(rec, ensure_ascii=False) + "\n"
        with _TRANSCRIPT_LOCK:
            with open(p, "a", encoding="utf-8") as f:
                f.write(line)
    except Exception:
        pass


def make_veriread_rollout_fn(setup: Any, *, cfg: FireworksVeriReadConfig) -> Callable[..., Any]:
    """Build a Fireworks `async_rl_loop_serverless` `RolloutFn` for VeriRead."""
    from fireworks.training.sdk.routing import concat_routing, routing_has_gaps
    from training.examples.rl.visual_toolbench.rollout import (
        _resolve_image_pad_id,
        assert_sampler_prompt_matches_model_input,
        flatten_multimodal_model_input,
    )
    from training.utils.rl.rollout import RolloutRun, RolloutSample
    from training.utils.rl.rollout.renderer import (
        _completion_logprobs_from_sampled_completion,
        build_multimodal_completions_prompt_token_ids,
    )
    from training.utils.rl.router_replay import reference_gaps, require_references
    from training.utils.supervised import build_renderer

    sampler = setup.sampler
    tokenizer = setup.tokenizer
    renderer = build_renderer(
        tokenizer,
        setup.tokenizer_id,
        cfg.renderer_name,
        base_model=setup.base_model,
    )
    image_pad_id = _resolve_image_pad_id(tokenizer, renderer)
    reward_engine = RewardEngine()
    tool_specs = _fireworks_tool_specs()

    train_sample_kwargs = dict(setup.sample_kwargs)
    train_sample_kwargs.pop("logprobs", None)
    train_sample_kwargs.pop("return_token_ids", None)

    eval_sample_kwargs = {
        k: v
        for k, v in train_sample_kwargs.items()
        if k
        not in (
            "include_routing_matrix",
            "echo",
            "sampling_mask",
            "top_sampling_logprobs",
            "top_sampling_format",
            "sample_extra_tokens",
            "sample_extra_format",
        )
    }
    eval_sample_kwargs["temperature"] = cfg.eval_temperature
    eval_sample_kwargs["max_tokens"] = cfg.eval_max_completion_tokens

    stop_ids = renderer.get_stop_sequences()
    stop_strings = [
        tokenizer.decode([s], skip_special_tokens=False) if isinstance(s, int) else str(s)
        for s in stop_ids
    ]

    async def rollout_fn(row: dict[str, Any], *, evaluation: bool = False) -> Any:
        task: TaskSpec = row["task"]
        use_tools = bool(cfg.enable_tools and row.get("enable_tools", True))
        max_turns = max(1, int(cfg.max_turns)) if use_tools else 1
        sample_kwargs = eval_sample_kwargs if evaluation else train_sample_kwargs
        router_replay_requested = bool(sample_kwargs.get("include_routing_matrix"))
        router_replay_completion_only = router_replay_requested and not bool(
            sample_kwargs.get("echo", False)
        )

        sys_prompt = (
            TOOL_SYSTEM_PROMPT
            if use_tools
            else "You are a precise OCR and visual document analysis engine. Follow the output format strictly."
        )
        if use_tools and hasattr(renderer, "create_conversation_prefix_with_tools"):
            messages: list[dict[str, Any]] = list(
                renderer.create_conversation_prefix_with_tools(tool_specs, sys_prompt)
            )
        else:
            messages = [{"role": "system", "content": sys_prompt}]

        executor = await asyncio.to_thread(
            VisualToolExecutor, task.image_path, image_transform=task.image_transform
        )
        init_img_url = await asyncio.to_thread(
            _pil_to_png_data_url, executor.orig_image, cfg.max_image_side
        )
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": init_img_url},
                    {"type": "text", "text": task.prompt},
                ],
            }
        )

        segments: list[dict[str, Any]] = []
        turn_trace: list[dict[str, Any]] = []
        tool_calls_used = 0
        final_answer = ""
        truncated = False
        parse_error = False

        try:
            for turn_idx in range(1, max_turns + 1):
                model_input = renderer.build_generation_prompt(messages)
                if int(model_input.length) > cfg.max_prompt_tokens:
                    truncated = True
                    break

                prompt_ids, images = build_multimodal_completions_prompt_token_ids(
                    messages, model_input, tokenizer, renderer=renderer
                )
                _, text_prefix_ids, flattened_images = flatten_multimodal_model_input(
                    model_input, image_pad_id
                )
                if images != flattened_images:
                    raise RuntimeError("Renderer sampling images differ from trainer ModelInput images.")

                try:
                    completions = await sampler.sample_with_prompt_tokens(
                        prompt_ids,
                        n=1,
                        stop=stop_strings,
                        images=images,
                        logprobs=True,
                        return_token_ids=True,
                        **sample_kwargs,
                    )
                except Exception as exc:
                    logger.warning("VeriRead rollout sampling failed (%s): %s", task.task_id, str(exc)[:200])
                    return None
                if not completions:
                    return None

                comp = completions[0]
                prompt_len = int(comp.prompt_len)
                trainer_prompt_len = int(model_input.length)
                if prompt_len != trainer_prompt_len:
                    raise RuntimeError(
                        f"Sampler/trainer multimodal prompt length mismatch "
                        f"({prompt_len} vs {trainer_prompt_len}) on {task.task_id}"
                    )
                full_tokens = [int(t) for t in comp.full_tokens]
                assert_sampler_prompt_matches_model_input(model_input, full_tokens, prompt_len)

                out_tokens = full_tokens[prompt_len:]
                if not out_tokens:
                    return None

                sampling_logprobs = _completion_logprobs_from_sampled_completion(
                    comp,
                    prompt_len=prompt_len,
                    completion_len=len(out_tokens),
                    attr="sampling_logprobs",
                    source="sampling_logprobs",
                    required=True,
                )
                raw_logprobs = _completion_logprobs_from_sampled_completion(
                    comp,
                    prompt_len=prompt_len,
                    completion_len=len(out_tokens),
                    attr="inference_logprobs",
                    source="raw inference logprobs",
                    required=True,
                )
                if sampling_logprobs is None or raw_logprobs is None:
                    return None

                routing_matrices = require_references(getattr(comp, "routing_matrices", None))
                if router_replay_requested:
                    if not routing_matrices:
                        raise RuntimeError("Router Replay requested but sampler returned no routing_matrices.")
                    expected_routes = (
                        len(out_tokens) if router_replay_completion_only else prompt_len + len(out_tokens) - 1
                    )
                    if len(routing_matrices) != expected_routes:
                        raise RuntimeError(
                            f"Router Replay misaligned ({len(routing_matrices)} vs {expected_routes})"
                        )
                    if routing_has_gaps(routing_matrices):
                        raise RuntimeError("Router Replay returned empty routing matrices.")

                finish_reason = str(getattr(comp, "finish_reason", "stop"))
                if cfg.filter_truncated_rollouts and finish_reason.lower() == "length":
                    return None

                segments.append(
                    {
                        "model_input": model_input,
                        "text_prefix_ids": text_prefix_ids,
                        "out_tokens": out_tokens,
                        "sampling_logprobs": sampling_logprobs,
                        "raw_logprobs": raw_logprobs,
                        "routing_matrices": routing_matrices,
                        "captures": {
                            key: concat_routing(reference_gaps(prompt_len - 1), require_references(refs))
                            for key in (
                                "top_sampling_references",
                                "sampling_mask_references",
                                "sample_extra_references",
                            )
                            if (refs := getattr(comp, key, None)) is not None
                        },
                        "finish_reason": finish_reason,
                    }
                )

                parsed_msg, _termination = renderer.parse_response(out_tokens)
                messages.append(parsed_msg)

                unparsed = parsed_msg.get("unparsed_tool_calls") or []
                tool_calls = _extract_tool_calls(parsed_msg) if use_tools else []
                if unparsed and not tool_calls:
                    parse_error = True
                    final_answer = ""
                    break

                budget_remaining = max(0, cfg.max_tool_calls - tool_calls_used)
                if tool_calls and turn_idx < max_turns and budget_remaining > 0:
                    allowed = tool_calls[: min(3, budget_remaining)]
                    turn_calls_log: list[dict[str, Any]] = []
                    for tc in allowed:
                        res = await asyncio.to_thread(executor.execute, tc, turn_idx, False)
                        tool_calls_used += 1
                        if evaluation and cfg.eval_transcript_log_path:
                            turn_calls_log.append(
                                {
                                    "name": tc.name,
                                    "arguments": tc.arguments,
                                    "ok": res.ok,
                                    "message": res.message[:200],
                                }
                            )
                        if res.ok:
                            tool_img_url = await asyncio.to_thread(
                                _pil_to_png_data_url, executor._current, cfg.max_image_side
                            )
                            if cfg.tool_image_in_user_turn:
                                tool_msg: dict[str, Any] = {
                                    "role": "tool",
                                    "name": tc.name,
                                    "content": [{"type": "text", "text": res.message}],
                                }
                                if tc.call_id:
                                    tool_msg["tool_call_id"] = tc.call_id
                                messages.append(tool_msg)
                                messages.append(
                                    {
                                        "role": "user",
                                        "content": [
                                            {"type": "image", "image": tool_img_url},
                                            {"type": "text", "text": "(tool output image above)"},
                                        ],
                                    }
                                )
                            else:
                                tool_msg = {
                                    "role": "tool",
                                    "name": tc.name,
                                    "content": [
                                        {"type": "text", "text": res.message},
                                        {"type": "image", "image": tool_img_url},
                                    ],
                                }
                                if tc.call_id:
                                    tool_msg["tool_call_id"] = tc.call_id
                                messages.append(tool_msg)
                        else:
                            tool_msg = {
                                "role": "tool",
                                "name": tc.name,
                                "content": [{"type": "text", "text": res.message}],
                            }
                            if tc.call_id:
                                tool_msg["tool_call_id"] = tc.call_id
                            messages.append(tool_msg)

                    if evaluation and cfg.eval_transcript_log_path:
                        turn_trace.append(
                            {
                                "turn": turn_idx,
                                "thinking": _extract_thinking(parsed_msg)[:2000],
                                "text": _extract_text(parsed_msg)[:1000],
                                "tool_calls": turn_calls_log,
                            }
                        )

                    if turn_idx >= max_turns - 1 or tool_calls_used >= cfg.max_tool_calls:
                        messages.append(
                            {
                                "role": "user",
                                "content": "FINAL TURN: Tool calls are now disabled. Return ONLY your final answer in the exact requested format.",
                            }
                        )
                    continue

                # Final answer turn
                truncated = bool(tool_calls) and (turn_idx >= max_turns or budget_remaining <= 0)
                final_answer = "" if truncated else _extract_text(parsed_msg)
                if evaluation and cfg.eval_transcript_log_path:
                    turn_trace.append(
                        {
                            "turn": turn_idx,
                            "thinking": _extract_thinking(parsed_msg)[:2000],
                            "text": final_answer,
                            "tool_calls": [],
                        }
                    )
                break

            if not segments:
                return None

            if parse_error:
                rb = RewardBreakdown(total=-0.1)
                reward_scalar = -0.1
            else:
                rb = reward_engine.score(
                    task,
                    final_answer,
                    tool_calls_used=tool_calls_used,
                    truncated=truncated,
                    tool_history=executor.history,
                )
                reward_scalar = (
                    shape_training_reward(rb, cfg.reward_scale)
                    if (cfg.shape_reward and not evaluation)
                    else float(rb.total)
                )

            if evaluation and cfg.eval_transcript_log_path:
                _write_transcript(
                    cfg.eval_transcript_log_path, task, final_answer, rb, truncated, turn_trace
                )

            rollout_samples = [
                RolloutSample(
                    tokens=seg["text_prefix_ids"] + seg["out_tokens"],
                    logprobs=[0.0] * len(seg["text_prefix_ids"]) + seg["sampling_logprobs"],
                    loss_mask=[0] * len(seg["text_prefix_ids"]) + [1] * len(seg["out_tokens"]),
                    reward=float(reward_scalar),
                    finish_reason=seg["finish_reason"],
                    text=final_answer,
                    prompt_model_input=seg["model_input"],
                    routing_matrices=seg["routing_matrices"],
                    **seg["captures"],
                    raw_logprobs=[0.0] * len(seg["text_prefix_ids"]) + seg["raw_logprobs"],
                )
                for seg in segments
            ]
            return RolloutRun(
                segments=rollout_samples,
                metadata={
                    "task_type": task.task_type,
                    "output_format": task.output_format,
                    "code": task.code,
                    "raw_total": float(rb.total),
                    "format_reward": float(rb.format_reward),
                    "text_reward": float(rb.text_reward),
                    "geometry_reward": float(rb.geometry_reward),
                    "vqa_reward": float(rb.vqa_reward),
                    "tool_bonus": float(rb.tool_bonus),
                    "tool_calls_used": int(tool_calls_used),
                    "num_turns": len(segments),
                    "truncated": bool(truncated),
                },
            )
        finally:
            executor = None  # release PIL buffers promptly

    return rollout_fn


def make_veriread_evaluation_fn(
    eval_rows: Sequence[Mapping[str, Any]],
    *,
    max_concurrency: int = 16,
) -> Callable[[int, Callable[..., Any]], Any]:
    """Held-out evaluation callback for `async_rl_loop_serverless`."""

    async def evaluate(step: int, rollout_fn: Callable[..., Any]) -> dict[str, float]:
        sem = asyncio.Semaphore(max(1, int(max_concurrency)))

        async def _one(row: Mapping[str, Any]) -> tuple[Mapping[str, Any], Any]:
            async with sem:
                try:
                    run = await rollout_fn(dict(row), evaluation=True)
                except Exception as exc:
                    logger.warning("Eval rollout failed (%s): %s", row.get("id"), str(exc)[:200])
                    run = None
                return row, run

        results = await asyncio.gather(*(_one(r) for r in eval_rows))

        totals: list[float] = []
        by_task: dict[str, list[float]] = defaultdict(list)
        by_fmt: dict[str, list[float]] = defaultdict(list)
        dropped = 0
        tool_calls_list: list[float] = []

        for row, run in results:
            task: TaskSpec = row["task"]
            if run is None:
                dropped += 1
                score = 0.0
            else:
                meta = getattr(run, "metadata", {}) or {}
                score = float(meta.get("raw_total", 0.0))
                tool_calls_list.append(float(meta.get("tool_calls_used", 0)))
            totals.append(score)
            by_task[task.task_type].append(score)
            by_fmt[task.output_format].append(score)

        metrics: dict[str, float] = {
            "eval/total": sum(totals) / max(1, len(totals)),
            "eval/n_tasks": float(len(totals)),
            "eval/dropped": float(dropped),
            "eval/tool_calls_mean": (
                sum(tool_calls_list) / len(tool_calls_list) if tool_calls_list else 0.0
            ),
        }
        for k, vals in sorted(by_task.items()):
            metrics[f"eval/task/{k}"] = sum(vals) / len(vals)
        for k, vals in sorted(by_fmt.items()):
            metrics[f"eval/fmt/{k}"] = sum(vals) / len(vals)

        print(
            f"[eval step={step}] total={metrics['eval/total']:.4f} "
            f"(n={len(totals)}, dropped={dropped}, tools={metrics['eval/tool_calls_mean']:.2f})",
            flush=True,
        )
        return metrics

    return evaluate
