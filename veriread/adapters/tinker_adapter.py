"""
Tinker / tinker-cookbook RL integration for veriread.

Provides:
  - `OCRMessageEnv`: single-use multi-turn `tinker_cookbook.rl.MessageEnv` supporting native
    multimodal `ImagePart` tool responses (`crop_zoom`, `rotate_view`, `flip_view`, `enhance_view`,
    `grid_overlay`, `highlight_box`, `draw_ruler`, `mask_region`, `reset_view`) and zero-LLM-judge
    decomposed rewards via `RewardEngine`.
  - `OCREnvGroupBuilder`: pickle-safe `tinker_cookbook.rl.EnvGroupBuilder` that spawns `group_size`
    independent `EnvFromMessageEnv` rollouts on the same `TaskSpec` for GRPO advantage centering,
    with per-category/task/format `logging_tags()`.
  - `OCRRLDataset` & `OCRRLDatasetBuilder`: deterministically shuffled `RLDataset` / `@chz.chz`
    `RLDatasetBuilder` with smooth two-knob curriculum scheduling (`image_complexity` x `task_complexity`)
    and optional frozen eval manifest support.

Works with both Thinking Machines Lab's Inkling family (via `tml-renderers`) and Qwen3.5/3.6 VLMs.
Install Tinker dependencies via: `pip install tinker tinker-cookbook tml-renderers chz`
"""
from __future__ import annotations

import dataclasses
import functools
import json
import random
from pathlib import Path
from typing import Any

from PIL import Image

from ..curriculum import CurriculumScheduler
from ..dataset import OCRDataset
from ..env import load_eval_manifest
from ..rewards import RewardEngine
from ..rl_hygiene import apply_tight_grounding_training_reward, build_grounding_task_boosts
from ..tasks import TaskGenerator, TaskSpec, sync_task_pixel_size
from ..tools import TOOL_SCHEMAS, TOOL_SYSTEM_PROMPT, ToolCall, VisualToolExecutor, parse_tool_calls

# Optional Tinker Cookbook imports: gracefully fall back to lightweight base classes when
# tinker-cookbook is not installed (e.g., unit tests or non-Tinker training stacks).
try:
    import chz  # type: ignore[import-not-found]
    from tinker_cookbook import model_info, renderers, tokenizer_utils  # type: ignore[import-not-found]
    from tinker_cookbook.rl.message_env import (  # type: ignore[import-not-found]
        EnvFromMessageEnv,
        MessageEnv,
        MessageStepResult,
    )
    from tinker_cookbook.rl.types import (  # type: ignore[import-not-found]
        EnvGroupBuilder,
        RLDataset,
        RLDatasetBuilder,
    )

    HAS_TINKER_COOKBOOK = True
except ImportError:  # pragma: no cover - exercised in environments without tinker-cookbook
    HAS_TINKER_COOKBOOK = False
    chz = None  # type: ignore[assignment]
    model_info = None  # type: ignore[assignment]
    renderers = None  # type: ignore[assignment]
    tokenizer_utils = None  # type: ignore[assignment]

    @dataclasses.dataclass
    class MessageStepResult:  # type: ignore[no-redef]
        reward: float
        episode_done: bool
        next_messages: list[dict[str, Any]]
        metrics: dict[str, float] = dataclasses.field(default_factory=dict)
        logs: dict[str, Any] = dataclasses.field(default_factory=dict)
        next_stop_condition: Any = None

    class MessageEnv:  # type: ignore[no-redef]
        pass

    class EnvFromMessageEnv:  # type: ignore[no-redef]
        def __init__(self, renderer: Any, message_env: Any, **kwargs: Any):
            self.renderer = renderer
            self.message_env = message_env
            self.kwargs = kwargs

    class EnvGroupBuilder:  # type: ignore[no-redef]
        pass

    class RLDataset:  # type: ignore[no-redef]
        pass

    class RLDatasetBuilder:  # type: ignore[no-redef]
        pass


def _chz_or_dataclass(cls: type) -> type:
    if HAS_TINKER_COOKBOOK and chz is not None:
        return chz.chz(cls)
    return dataclasses.dataclass(cls)


def _resize_pil(im: Image.Image, max_side: int) -> Image.Image:
    work = im.convert("RGB")
    if max(work.size) > max_side:
        work = work.copy()
        work.thumbnail((max_side, max_side), Image.LANCZOS)
    return work


def _tinker_tool_specs() -> list[Any]:
    """Convert `TOOL_SCHEMAS` into Tinker Cookbook `ToolSpec` objects (or dicts if offline)."""
    specs: list[Any] = []
    tool_spec_cls = getattr(renderers, "ToolSpec", None) if renderers is not None else None
    for entry in TOOL_SCHEMAS:
        fn = entry["function"]
        if tool_spec_cls is not None:
            specs.append(
                tool_spec_cls(
                    name=fn["name"],
                    description=fn["description"],
                    parameters=fn["parameters"],
                )
            )
        else:
            specs.append({
                "name": fn["name"],
                "description": fn["description"],
                "parameters": fn["parameters"],
            })
    return specs


def _extract_text_content(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [str(p.get("text") or "") for p in content if isinstance(p, dict) and p.get("type") == "text"]
        return "\n".join(parts).strip()
    return str(content or "")


def _extract_tinker_tool_calls(message: dict[str, Any]) -> list[ToolCall]:
    """Extract tool calls from Tinker Cookbook `Message` (typed ToolCall objects, dicts, or XML tags)."""
    raw_tcs = message.get("tool_calls") or []
    calls: list[ToolCall] = []
    for tc in raw_tcs:
        if isinstance(tc, dict):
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
    # Fallback to <tool_call>{...}</tool_call> XML tags in text content
    return parse_tool_calls(_extract_text_content(message))


class _EffortBoundRenderer:
    """
    Lightweight proxy around a Tinker Cookbook renderer (such as `TmlV0Renderer`) that binds a
    specific default `effort` value for `build_generation_prompt` and `build_supervised_examples`
    while sharing the underlying tokenizer/wheel renderer cache.
    """

    def __init__(self, base_renderer: Any, effort: float):
        self._base = base_renderer
        self.effort = float(effort)

    def build_generation_prompt(self, *args: Any, **kwargs: Any) -> Any:
        if "effort" not in kwargs:
            kwargs["effort"] = self.effort
        try:
            return self._base.build_generation_prompt(*args, **kwargs)
        except TypeError:
            kwargs.pop("effort", None)
            return self._base.build_generation_prompt(*args, **kwargs)

    def build_supervised_examples(self, *args: Any, **kwargs: Any) -> Any:
        if "effort" not in kwargs:
            kwargs["effort"] = self.effort
        try:
            return self._base.build_supervised_examples(*args, **kwargs)
        except TypeError:
            kwargs.pop("effort", None)
            return self._base.build_supervised_examples(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)


@functools.lru_cache(maxsize=8)
def _build_base_tinker_renderer(
    model_name: str,
    renderer_name: str | None = None,
) -> Any:
    if not HAS_TINKER_COOKBOOK:
        raise RuntimeError(
            "tinker-cookbook is not installed. Install with: pip install tinker tinker-cookbook tml-renderers chz"
        )
    rname = renderer_name or model_info.get_recommended_renderer_name(model_name)
    tokenizer = tokenizer_utils.get_tokenizer(model_name)
    kwargs: dict[str, Any] = {}

    # Attach HF image processor for non-tml-renderers VLMs (e.g. Qwen3.5 / Qwen3.6)
    try:
        is_tml = tokenizer_utils.is_tml_renderers_model(model_name)
    except Exception:
        is_tml = "inkling" in model_name.lower()

    if not is_tml:
        try:
            from tinker_cookbook.image_processing_utils import get_image_processor  # type: ignore[import-not-found]

            kwargs["image_processor"] = get_image_processor(model_name)
        except Exception:
            pass

    return renderers.get_renderer(rname, tokenizer, **kwargs)


@functools.lru_cache(maxsize=32)
def build_tinker_renderer(
    model_name: str,
    renderer_name: str | None = None,
    thinking_effort: float | None = None,
) -> Any:
    """
    Construct (and cache) the recommended Tinker Cookbook renderer for `model_name`, automatically
    attaching a vision image processor when required (e.g. Qwen3.5/3.6 VLMs) and binding
    `thinking_effort` via `_EffortBoundRenderer` for `TmlV0Renderer` (Inkling).
    """
    base = _build_base_tinker_renderer(model_name, renderer_name=renderer_name)
    if thinking_effort is not None:
        return _EffortBoundRenderer(base, float(thinking_effort))
    return base


_TRANSCRIPT_LOCK = __import__("threading").Lock()


def _extract_thinking_content(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, list):
        parts = [
            str(p.get("thinking", ""))
            for p in content
            if isinstance(p, dict) and p.get("type") == "thinking" and p.get("thinking")
        ]
        return "\n".join(parts).strip()
    return ""


def shape_training_reward(r: float, scale: float = 2.0) -> float:
    """Smooth convex reward sharpening (no discontinuous threshold cliffs) matching Fireworks adapter."""
    if r < 0.0:
        return float(r * scale)
    rc = max(0.0, min(1.0, float(r)))
    shaped = 0.5 * rc + 0.5 * (rc * rc)
    return float(shaped * scale)


class OCRMessageEnv(MessageEnv):
    """
    Single-use multi-turn `tinker_cookbook.rl.MessageEnv` wrapping `TaskSpec`, `VisualToolExecutor`,
    and `RewardEngine`.

    Returns multimodal Cookbook `Message` dicts with `{"type": "image", "image": PIL.Image}` parts
    so both Inkling (`tml-renderers`) and Qwen VLMs receive crisp crops/rotations/scratchpad views.
    """

    def __init__(
        self,
        task: TaskSpec,
        renderer: Any | None = None,
        reward_engine: RewardEngine | None = None,
        max_turns: int = 9,
        enable_tools: bool = True,
        max_image_side: int = 1600,
        max_tool_calls: int | None = 8,
        transcript_log_path: str | None = None,
        shape_reward: bool = False,
        reward_scale: float = 2.0,
        tight_grounding_weight: float = 0.0,
    ):
        self.task = task
        self.renderer = renderer
        self.reward_engine = reward_engine or RewardEngine()
        self.max_turns = max(1, int(max_turns))
        self.enable_tools = enable_tools
        self.max_image_side = max_image_side
        self.max_tool_calls = max_tool_calls
        self.transcript_log_path = transcript_log_path
        self.shape_reward = bool(shape_reward)
        self.reward_scale = float(reward_scale)
        self.tight_grounding_weight = max(0.0, min(1.0, float(tight_grounding_weight)))

        self._executor: VisualToolExecutor | None = None
        self._turn = 0
        self._tool_calls_used = 0
        self._done = False
        self.history: list[dict[str, Any]] = []
        self._turn_trace: list[dict[str, Any]] = []

    def _ensure_executor(self) -> VisualToolExecutor:
        if self._executor is None:
            self._executor = VisualToolExecutor(
                self.task.image_path,
                image_transform=self.task.image_transform,
            )
        return self._executor

    def _write_transcript(self, final_answer: str, rb: RewardBreakdown, truncated: bool) -> None:
        if not self.transcript_log_path:
            return
        try:
            import time
            rec = {
                "ts": round(time.time(), 2),
                "task_id": self.task.task_id,
                "sample_id": self.task.sample_id,
                "code": self.task.code,
                "task_type": self.task.task_type,
                "output_format": self.task.output_format,
                "task_complexity": round(self.task.task_complexity, 3),
                "image_complexity": round(self.task.image_complexity, 3),
                "image_transform": self.task.image_transform,
                "prompt": self.task.prompt[:1600],
                "target": (self.task.target_text or json.dumps(self.task.target_vqa, ensure_ascii=False))[:2400],
                "final_answer": final_answer,
                "truncated": truncated,
                "turns": self._turn_trace,
                "reward_breakdown": rb.to_dict(),
            }
            p = Path(self.transcript_log_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            line = json.dumps(rec, ensure_ascii=False) + "\n"
            with _TRANSCRIPT_LOCK:
                with open(p, "a", encoding="utf-8") as f:
                    f.write(line)
        except Exception:
            pass

    def set_max_tool_calls(self, max_tool_calls: int) -> None:
        """RolloutLimits.max_tool_calls seam called by Tinker's EnvFromMessageEnv."""
        if self.max_tool_calls is None or max_tool_calls < self.max_tool_calls:
            self.max_tool_calls = max_tool_calls

    async def initial_observation(self) -> list[dict[str, Any]]:
        import asyncio

        tools_active = (
            self.enable_tools
            and self.max_turns > 1
            and (self.max_tool_calls is None or self.max_tool_calls > 0)
        )
        sys_prompt = (
            TOOL_SYSTEM_PROMPT
            if tools_active
            else "You are a precise OCR and visual document analysis engine. Follow the output format strictly."
        )
        prefix: list[dict[str, Any]]
        if tools_active and self.renderer is not None and hasattr(self.renderer, "create_conversation_prefix_with_tools"):
            prefix = list(self.renderer.create_conversation_prefix_with_tools(_tinker_tool_specs(), sys_prompt))
        else:
            prefix = [{"role": "system", "content": sys_prompt}]

        ex = await asyncio.to_thread(self._ensure_executor)
        init_img = _resize_pil(ex.orig_image, self.max_image_side)
        self.task = sync_task_pixel_size(self.task, init_img.size)
        user_msg: dict[str, Any] = {
            "role": "user",
            "content": [
                {"type": "image", "image": init_img},
                {"type": "text", "text": self.task.prompt},
            ],
        }
        self.history = prefix + [user_msg]
        return list(self.history)

    def observe_truncated_response(self, message: dict[str, Any]) -> list[dict[str, Any]]:
        """Continue-past-truncation seam (terminate_on_length=False)."""
        self.history.append(message)
        return list(self.history)

    def add_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Rollout-hook message injection seam (on_turn_begin)."""
        self.history.extend(messages)
        return list(self.history)

    async def step(self, message: dict[str, Any]) -> MessageStepResult:
        import asyncio

        if self._done:
            return MessageStepResult(reward=0.0, episode_done=True, next_messages=[])

        self._turn += 1
        self.history.append(message)

        # Handle unparsed tool calls surfaced by Tinker's renderer parser
        tools_active = (
            self.enable_tools
            and self.max_turns > 1
            and (self.max_tool_calls is None or self.max_tool_calls > 0)
        )
        unparsed = message.get("unparsed_tool_calls") or []
        tool_calls = _extract_tinker_tool_calls(message) if tools_active else []
        if unparsed and not tool_calls:
            self._done = True
            err_reward = shape_training_reward(-0.1, scale=self.reward_scale) if self.shape_reward else -0.1
            return MessageStepResult(
                reward=float(err_reward),
                episode_done=True,
                next_messages=[],
                metrics={"parse_error": 1.0, "turns_used": float(self._turn), "tool_calls_used": float(self._tool_calls_used)},
                logs={"parse_errors": [str(u) for u in unparsed]},
            )

        budget_remaining = (
            max(0, self.max_tool_calls - self._tool_calls_used)
            if self.max_tool_calls is not None
            else 3
        )

        if tool_calls and self._turn < self.max_turns and budget_remaining > 0:
            ex = await asyncio.to_thread(self._ensure_executor)
            allowed = tool_calls[: min(3, budget_remaining)]
            skipped = tool_calls[len(allowed) :]
            turn_calls_log: list[dict[str, Any]] = []
            for tc in allowed:
                res = await asyncio.to_thread(ex.execute, tc, self._turn, False)
                self._tool_calls_used += 1
                if self.transcript_log_path:
                    turn_calls_log.append({
                        "name": tc.name,
                        "arguments": tc.arguments,
                        "ok": res.ok,
                        "message": res.message[:200],
                    })
                parts: list[dict[str, Any]] = [{"type": "text", "text": res.message}]
                if res.ok:
                    parts.append({"type": "image", "image": _resize_pil(ex._current, self.max_image_side)})
                tool_msg: dict[str, Any] = {
                    "role": "tool",
                    "name": tc.name,
                    "content": parts,
                }
                if tc.call_id:
                    tool_msg["tool_call_id"] = tc.call_id
                self.history.append(tool_msg)

            has_native_tcs = bool(message.get("tool_calls"))
            for tc in skipped:
                if tc.call_id or has_native_tcs:
                    skip_msg: dict[str, Any] = {
                        "role": "tool",
                        "name": tc.name,
                        "content": [{"type": "text", "text": "Skipped (tool call cap reached)."}],
                    }
                    if tc.call_id:
                        skip_msg["tool_call_id"] = tc.call_id
                    self.history.append(skip_msg)

            if self.transcript_log_path:
                self._turn_trace.append({
                    "turn": self._turn,
                    "thinking": _extract_thinking_content(message)[:2000],
                    "text": _extract_text_content(message)[:1000],
                    "tool_calls": turn_calls_log,
                })

            is_final_turn = (self._turn >= self.max_turns - 1) or (
                self.max_tool_calls is not None and self._tool_calls_used >= self.max_tool_calls
            )
            if is_final_turn:
                self.history.append({
                    "role": "user",
                    "content": "FINAL TURN: Tool calls are now disabled. Return ONLY your final answer in the exact requested format.",
                })

            return MessageStepResult(
                reward=0.0,
                episode_done=False,
                next_messages=list(self.history),
                metrics={"tool_calls_executed": float(len(allowed))},
            )

        # Final answer evaluation (or truncated because model kept calling tools on last turn)
        self._done = True
        truncated = bool(tool_calls) and (self._turn >= self.max_turns or budget_remaining <= 0)
        raw_answer = "" if truncated else _extract_text_content(message)

        if self.transcript_log_path:
            self._turn_trace.append({
                "turn": self._turn,
                "thinking": _extract_thinking_content(message)[:2000],
                "text": raw_answer,
                "tool_calls": [],
            })

        rb = self.reward_engine.score(
            self.task,
            raw_answer,
            tool_calls_used=self._tool_calls_used,
            truncated=truncated,
            tool_history=(self._executor.history if self._executor else []),
        )
        self._write_transcript(raw_answer, rb, truncated)
        # Release PIL image buffers once the episode finishes to keep RAM flat across parallel rollouts
        self._executor = None  # type: ignore[assignment]
        self.history.clear()
        self._turn_trace.clear()
        is_vqa = self.task.target_vqa is not None
        has_geom = (
            self.task.output_format in ("json_canonical", "json_blocks", "json_pixels")
            or (
                self.task.output_format in ("json_dynamic", "json_schema_strict")
                and self.task.dynamic_spec is not None
                and self.task.dynamic_spec.box_key is not None
            )
            or self.task.task_type in ("vqa_grounded", "spot_text")
        )
        has_grouping = (not is_vqa) and self.task.output_format in ("json_canonical", "json_blocks")
        has_attr = (not is_vqa) and (
            self.task.output_format in ("json_canonical", "json_blocks")
            or (
                self.task.output_format in ("json_dynamic", "json_schema_strict")
                and self.task.dynamic_spec is not None
                and bool(self.task.dynamic_spec.extra_fields)
            )
        )
        metrics: dict[str, float] = {
            "reward/total": float(rb.total),
            "reward/base_total": float(rb.base_total),
            "reward/format": float(rb.format_reward),
            "reward/tool_bonus": float(rb.tool_bonus),
            "reward/length_penalty": float(rb.length_penalty),
            "episode/turns_used": float(self._turn),
            "episode/tool_calls_used": float(self._tool_calls_used),
            "episode/single_turn": 0.0 if self.enable_tools else 1.0,
            "episode/truncated": 1.0 if truncated else 0.0,
            "episode/repetition_loop": 1.0 if rb.details.get("repetition_loop") else 0.0,
            "episode/grounded_tool_hits": float(rb.details.get("grounded_hits", 0)),
        }
        if is_vqa:
            metrics["reward/vqa"] = float(rb.vqa_reward)
        else:
            metrics["reward/text"] = float(rb.text_reward)
        if has_geom:
            metrics["reward/geometry"] = float(rb.geometry_reward)
            if "tight_poly_iou" in rb.details:
                metrics["reward/tight_poly_iou"] = float(rb.details["tight_poly_iou"])
                metrics["reward/iou50"] = float(rb.details.get("iou50_rate", 0.0))
                metrics["reward/iou75"] = float(rb.details.get("iou75_rate", 0.0))
        if has_grouping:
            metrics["reward/grouping"] = float(rb.grouping_reward)
        if has_attr:
            metrics["reward/attribute"] = float(rb.attribute_reward)
        train_r = apply_tight_grounding_training_reward(
            rb,
            self.task.task_type,
            tight_grounding_weight=self.tight_grounding_weight,
        )
        step_reward = (
            shape_training_reward(float(train_r), scale=self.reward_scale)
            if self.shape_reward
            else float(train_r)
        )
        metrics["reward/base_total"] = float(rb.base_total)
        metrics["reward/shaped"] = float(step_reward)
        return MessageStepResult(
            reward=float(step_reward),
            episode_done=True,
            next_messages=[],
            metrics=metrics,
            logs={
                "task_id": self.task.task_id,
                "task_type": self.task.task_type,
                "output_format": self.task.output_format,
                "code": self.task.code,
                "image_transform": self.task.image_transform,
                "reward_breakdown": rb.to_dict(),
            },
        )


@dataclasses.dataclass
class OCREnvGroupBuilder(EnvGroupBuilder):
    """
    Pickle-safe Tinker `EnvGroupBuilder` spawning `group_size` independent `EnvFromMessageEnv`
    instances on the same `TaskSpec` for GRPO variance reduction.
    """

    task_manifest_dict: dict[str, Any]
    group_size: int = 8
    model_name: str = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
    renderer_name: str | None = None
    thinking_effort: float | None = None
    max_turns: int = 9
    enable_tools: bool = True
    max_image_side: int = 1600
    max_tool_calls: int | None = 8
    terminate_on_length: bool = True
    transcript_log_path: str | None = None
    shape_reward: bool = False
    reward_scale: float = 2.0
    tight_grounding_weight: float = 0.0
    min_group_reward_std: float = 0.0

    def logging_tags(self) -> list[str]:
        tags = [
            f"code:{self.task_manifest_dict.get('code', 'unk')}",
            f"task:{self.task_manifest_dict.get('task_type', 'unk')}",
            f"fmt:{self.task_manifest_dict.get('output_format', 'unk')}",
        ]
        if self.thinking_effort is not None:
            tags.append(f"effort:{self.thinking_effort:.2f}")
        return tags

    async def make_envs(self, renderer: Any | None = None) -> list[Any]:
        task = TaskSpec.from_manifest_dict(self.task_manifest_dict)
        rend = renderer
        if rend is None and HAS_TINKER_COOKBOOK:
            rend = build_tinker_renderer(
                self.model_name,
                renderer_name=self.renderer_name,
                thinking_effort=self.thinking_effort,
            )
        reward_engine = RewardEngine()
        envs: list[Any] = []
        for _ in range(self.group_size):
            msg_env = OCRMessageEnv(
                task=task,
                renderer=rend,
                reward_engine=reward_engine,
                max_turns=self.max_turns,
                enable_tools=self.enable_tools,
                max_image_side=self.max_image_side,
                max_tool_calls=self.max_tool_calls,
                transcript_log_path=self.transcript_log_path,
                shape_reward=self.shape_reward,
                reward_scale=self.reward_scale,
                tight_grounding_weight=self.tight_grounding_weight,
            )
            envs.append(
                EnvFromMessageEnv(
                    renderer=rend,
                    message_env=msg_env,
                )
            )
        return envs

    async def compute_group_rewards(self, trajectory_group: list[Any], env_group: list[Any]) -> list[tuple[float, dict[str, float]]]:
        if self.min_group_reward_std > 0.0 and len(trajectory_group) >= 2:
            import statistics

            rs: list[float] = []
            for traj in trajectory_group:
                transitions = getattr(traj, "transitions", None) or []
                rs.append(sum(float(getattr(t, "reward", 0.0)) for t in transitions))
            std_r = statistics.pstdev(rs) if len(rs) >= 2 else 0.0
            if std_r < self.min_group_reward_std:
                mean_r = statistics.mean(rs)
                # Flatten near-constant group to exact mean_r so remove_constant_reward_groups drops it
                return [(mean_r - r_i, {"episode/low_var_suppressed": 1.0}) for r_i in rs]
            return [(0.0, {"episode/low_var_suppressed": 0.0}) for _ in rs]
        return [(0.0, {}) for _ in trajectory_group]

    async def cleanup(self) -> None:
        return None


def _sample_effort_for_complexity(
    efforts: tuple[float, ...],
    tc: float,
    rng: random.Random,
) -> float:
    """Sample a thinking effort level softly tilted toward higher effort on harder tasks."""
    import math

    if len(efforts) == 1:
        return float(efforts[0])
    target = 0.20 + 0.75 * max(0.0, min(1.0, tc))
    weights = [math.exp(-(((e - target) / 0.30) ** 2)) + 0.10 for e in efforts]
    return float(rng.choices(efforts, weights=weights, k=1)[0])


class OCRRLDataset(RLDataset):
    """
    Tinker `RLDataset` producing shuffled batches of `OCREnvGroupBuilder`s with a soft
    probabilistic two-knob curriculum (`image_complexity` and `task_complexity`) and optional
    mixed per-task `training_efforts` (e.g. 0.25 / 0.50 / 0.75 / 0.90).

    Unlike hard tier cutoffs, each training item samples `task_complexity` from a Gaussian around
    the moving curriculum mean plus a `hard_task_prob` tail from harder tiers `[0.50, 1.0]`, so
    hard tasks are seen from the start at lower probability and ramp up smoothly over training.
    """

    def __init__(
        self,
        dataset: OCRDataset,
        batch_size: int = 16,
        group_size: int = 8,
        num_batches: int = 500,
        seed: int = 42,
        model_name: str = "thinkingmachines/Inkling-2-Mini:peft:65536:free",
        renderer_name: str | None = None,
        thinking_effort: float | None = 0.9,
        training_efforts: tuple[float, ...] | None = (0.9,),
        image_complexity_start: float = 0.35,
        image_complexity_end: float = 0.88,
        task_complexity_start: float = 0.35,
        task_complexity_end: float = 0.92,
        task_complexity_std: float = 0.22,
        hard_task_prob: float = 0.20,
        curriculum_window: float = 0.25,
        max_turns: int = 9,
        enable_tools: bool = True,
        single_turn_prob: float = 0.30,
        shape_reward: bool = False,
        reward_scale: float = 2.0,
        tight_grounding_weight: float = 0.0,
        grounding_boost: float = 1.0,
        min_group_reward_std: float = 0.0,
        max_image_side: int = 1600,
        max_tool_calls: int | None = 8,
        frozen_specs: list[TaskSpec] | None = None,
        transcript_log_path: str | None = None,
        adaptive_rebalance: bool = True,
        eval_transcript_log_path: str | None = None,
        eval_size: int = 0,
    ):
        self.dataset = dataset
        self.batch_size = max(1, int(batch_size))
        self.group_size = max(1, int(group_size))
        self.seed = int(seed)
        self.model_name = model_name
        self.renderer_name = renderer_name
        self.thinking_effort = thinking_effort
        self.training_efforts = tuple(float(e) for e in training_efforts) if training_efforts else None
        self.image_complexity_start = float(image_complexity_start)
        self.image_complexity_end = float(image_complexity_end)
        self.task_complexity_start = float(task_complexity_start)
        self.task_complexity_end = float(task_complexity_end)
        self.task_complexity_std = max(0.0, float(task_complexity_std))
        self.hard_task_prob = max(0.0, min(1.0, float(hard_task_prob)))
        self.curriculum_window = float(curriculum_window)
        self.max_turns = int(max_turns)
        self.enable_tools = bool(enable_tools)
        self.single_turn_prob = max(0.0, min(1.0, float(single_turn_prob)))
        self.shape_reward = bool(shape_reward)
        self.reward_scale = float(reward_scale)
        self.tight_grounding_weight = max(0.0, min(1.0, float(tight_grounding_weight)))
        self.grounding_boost = max(1.0, float(grounding_boost))
        self.task_type_boosts = build_grounding_task_boosts(self.grounding_boost)
        self.min_group_reward_std = max(0.0, float(min_group_reward_std))
        self.max_image_side = int(max_image_side)
        self.max_tool_calls = max_tool_calls
        self.frozen_specs = frozen_specs
        self.transcript_log_path = transcript_log_path
        self.adaptive_rebalance = bool(adaptive_rebalance) and (frozen_specs is None)
        self.eval_transcript_log_path = eval_transcript_log_path
        self.eval_size = max(0, int(eval_size))
        self._eval_passes_seen = 0
        self._transcript_byte_offset = 0
        self._pending_eval_lines: list[str] = []
        self._adaptive_active = False
        self._task_gen = TaskGenerator(
            dataset=self.dataset,
            prompt_split="eval" if self.frozen_specs is not None else "train",
        )
        self._adaptive: Any = None
        if self.adaptive_rebalance:
            from .fireworks_adapter import AdaptiveTaskSampler

            self._adaptive = AdaptiveTaskSampler(
                self.dataset,
                num_rows=max(1, int(num_batches) * self.batch_size),
                single_turn_prob=self.single_turn_prob,
                negative_pool=self._task_gen.negative_pool,
                task_type_boosts=self.task_type_boosts,
            )

        if self.frozen_specs is not None:
            self.num_batches = max(1, (len(self.frozen_specs) + self.batch_size - 1) // self.batch_size)
        else:
            self.num_batches = max(1, int(num_batches))

    def _maybe_rebalance_from_eval_transcripts(self) -> None:
        if not self.adaptive_rebalance or self._adaptive is None:
            return
        if not self.eval_transcript_log_path or self.eval_size <= 0:
            return
        p = Path(self.eval_transcript_log_path)
        try:
            st = p.stat()
        except FileNotFoundError:
            return
        except Exception:
            return
        if st.st_size < self._transcript_byte_offset:
            self._transcript_byte_offset = 0
            self._pending_eval_lines.clear()
        if st.st_size > self._transcript_byte_offset:
            try:
                with open(p, "rb") as rf:
                    rf.seek(self._transcript_byte_offset)
                    raw_new = rf.read()
                last_nl = raw_new.rfind(b"\n")
                if last_nl >= 0:
                    complete_bytes = raw_new[: last_nl + 1]
                    self._transcript_byte_offset += last_nl + 1
                    for ln in complete_bytes.decode("utf-8", errors="replace").splitlines():
                        if ln.strip():
                            self._pending_eval_lines.append(ln)
            except Exception:
                return
        min_new = max(1, int(0.8 * self.eval_size))
        if len(self._pending_eval_lines) < min_new:
            return

        from collections import defaultdict
        from .fireworks_adapter import complexity_bucket

        chunk = list(self._pending_eval_lines)
        self._pending_eval_lines.clear()
        if len(chunk) > self.eval_size:
            chunk = chunk[-self.eval_size :]
        task_scores: dict[str, list[float]] = defaultdict(list)
        complexity_scores: dict[str, list[float]] = defaultdict(list)
        for ln in chunk:
            try:
                rec = json.loads(ln)
            except Exception:
                continue
            rb = rec.get("reward_breakdown") or {}
            score = float(rb.get("total", 0.0))
            tt = rec.get("task_type")
            if tt:
                task_scores[str(tt)].append(score)
            tc = rec.get("task_complexity")
            if tc is not None:
                complexity_scores[complexity_bucket(float(tc))].append(score)

        metrics = self._adaptive.update_from_eval(task_scores, complexity_scores)
        self._eval_passes_seen += 1
        self._adaptive_active = True
        completed_passes = self._eval_passes_seen
        try:
            log_rec = {
                "eval_pass": completed_passes,
                "n_eval_tasks": len(chunk),
                "task_type_weights": dict(self._adaptive.task_type_weights),
                "complexity_probs": dict(self._adaptive.complexity_probs),
                "metrics": metrics,
            }
            with open(p.parent / "adaptive_weights.jsonl", "a", encoding="utf-8") as wf:
                wf.write(json.dumps(log_rec, ensure_ascii=False) + "\n")
            print(
                f"[adaptive] Rebalanced from eval pass #{completed_passes} ({len(chunk)} tasks): "
                f"complexity_probs={ {k: round(v, 3) for k, v in self._adaptive.complexity_probs.items()} }, "
                f"top_task_weights={sorted(((k, round(v, 2)) for k, v in self._adaptive.task_type_weights.items()), key=lambda x: -x[1])[:6]}",
                flush=True,
            )
        except Exception:
            pass

    def __len__(self) -> int:
        return self.num_batches

    def get_batch(self, index: int) -> list[OCREnvGroupBuilder]:
        if index < 0 or index >= self.num_batches:
            raise IndexError(f"Batch index {index} out of range [0, {self.num_batches})")

        if self.frozen_specs is not None:
            start = index * self.batch_size
            chunk = self.frozen_specs[start : start + self.batch_size]
            return [self._wrap_spec(sp, effort=self.thinking_effort) for sp in chunk]

        self._maybe_rebalance_from_eval_transcripts()

        frac = index / max(1, self.num_batches - 1)
        ic_mean = self.image_complexity_start + frac * (self.image_complexity_end - self.image_complexity_start)
        tc_mean = self.task_complexity_start + frac * (self.task_complexity_end - self.task_complexity_start)

        rng = random.Random(self.seed * 1000003 + index)
        sched = CurriculumScheduler(
            image_complexity=ic_mean,
            task_complexity=tc_mean,
            window=self.curriculum_window,
        )

        if self._adaptive_active and self._adaptive is not None:
            task_type_weights = dict(self._adaptive.task_type_weights)
        elif self.task_type_boosts:
            task_type_weights = dict(self.task_type_boosts)
        else:
            task_type_weights = None
        comp_buckets: list[tuple[str, float, float]] | None = None
        comp_weights: list[float] | None = None
        if self._adaptive_active and self._adaptive is not None:
            from .fireworks_adapter import COMPLEXITY_BUCKETS

            comp_buckets = list(COMPLEXITY_BUCKETS)
            comp_weights = [max(0.01, float(self._adaptive.complexity_probs.get(name, 0.25))) for name, _, _ in comp_buckets]

        builders: list[OCREnvGroupBuilder] = []
        for j in range(self.batch_size):
            # Sample task complexity from adaptive hardness buckets once an eval has run,
            # otherwise fall back to smooth Gaussian curriculum + hard-tier exploration tail.
            if comp_buckets is not None and comp_weights is not None:
                _, lo, hi = rng.choices(comp_buckets, weights=comp_weights, k=1)[0]
                tc_item = rng.uniform(max(0.10, lo), hi)
            elif self.hard_task_prob > 0.0 and rng.random() < self.hard_task_prob:
                tc_item = rng.uniform(max(0.50, tc_mean), 1.0)
            elif self.task_complexity_std > 0.0:
                tc_item = max(0.10, min(1.0, rng.gauss(tc_mean, self.task_complexity_std)))
            else:
                tc_item = tc_mean

            # Category-stratified image sampling across all 61 categories:
            # 25% wide complexity (uniform within category), 75% curriculum-targeted within category
            if j % 4 == 0:
                ic_item = rng.uniform(0.10, 0.95)
            else:
                ic_item = min(1.0, max(0.10, ic_mean + (0.15 if tc_item >= 0.70 else 0.0)))
            sample = sched.sample_image(self.dataset, rng, image_complexity=ic_item, stratified_by_code=True)

            is_single_turn = (not self.enable_tools) or (self.single_turn_prob > 0.0 and rng.random() < self.single_turn_prob)
            spec = self._task_gen.generate(
                sample,
                task_complexity=tc_item,
                rng=rng,
                single_turn=is_single_turn,
                task_type_weights=task_type_weights,
            )
            effort = (
                _sample_effort_for_complexity(self.training_efforts, tc_item, rng)
                if self.training_efforts
                else self.thinking_effort
            )
            builders.append(self._wrap_spec(spec, effort=effort))
        return builders

    def _wrap_spec(self, spec: TaskSpec, effort: float | None = None) -> OCREnvGroupBuilder:
        item_single_turn = bool((spec.metadata or {}).get("single_turn", False))
        return OCREnvGroupBuilder(
            task_manifest_dict=spec.to_manifest_dict(),
            group_size=self.group_size,
            model_name=self.model_name,
            renderer_name=self.renderer_name,
            thinking_effort=self.thinking_effort if effort is None else effort,
            max_turns=1 if item_single_turn else self.max_turns,
            enable_tools=False if item_single_turn else self.enable_tools,
            max_image_side=self.max_image_side,
            max_tool_calls=0 if item_single_turn else self.max_tool_calls,
            transcript_log_path=self.transcript_log_path,
            shape_reward=self.shape_reward,
            reward_scale=self.reward_scale,
            tight_grounding_weight=self.tight_grounding_weight,
            min_group_reward_std=self.min_group_reward_std,
        )


@_chz_or_dataclass
class OCRRLDatasetBuilder(RLDatasetBuilder):
    """
    `chz`-compatible `tinker_cookbook.rl.RLDatasetBuilder` for `veriread`.

    Pass directly into `tinker_cookbook.rl.train.Config(dataset_builder=OCRRLDatasetBuilder(...))`.
    """

    dataset_root: str
    is_manifest_jsonl: bool = False
    eval_manifest_path: str | None = None
    model_name: str = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
    renderer_name: str | None = None
    thinking_effort: float | None = 0.9
    training_efforts: tuple[float, ...] | None = (0.9,)
    eval_thinking_effort: float | None = 0.9
    batch_size: int = 16
    group_size: int = 8
    num_batches: int = 500
    seed: int = 42
    image_complexity_start: float = 0.35
    image_complexity_end: float = 0.88
    task_complexity_start: float = 0.35
    task_complexity_end: float = 0.92
    task_complexity_std: float = 0.22
    hard_task_prob: float = 0.20
    curriculum_window: float = 0.25
    max_turns: int = 9
    enable_tools: bool = True
    single_turn_prob: float = 0.30
    shape_reward: bool = False
    reward_scale: float = 2.0
    tight_grounding_weight: float = 0.0
    grounding_boost: float = 1.0
    min_group_reward_std: float = 0.05
    max_image_side: int = 1600
    max_tool_calls: int | None = 8
    eval_batch_size: int = 16
    quality_flags_path: str | None = None
    exclude_sample_ids_path: str | None = None
    eval_transcript_log_path: str | None = None
    gold_only: bool = False
    max_train_lines: int | None = None
    adaptive_rebalance: bool = True

    def get_renderer(self) -> Any:
        """Return the underlying Tinker Renderer recorded with checkpoints (tinker-cookbook >= 0.9.0)."""
        if not HAS_TINKER_COOKBOOK:
            return None
        rend = _build_base_tinker_renderer(self.model_name, renderer_name=self.renderer_name)
        return rend if hasattr(rend, "to_config") else None

    async def __call__(self) -> tuple[OCRRLDataset, OCRRLDataset | None]:
        exclude_ids: set[str] | None = None
        if self.exclude_sample_ids_path and Path(self.exclude_sample_ids_path).exists():
            raw_ex = json.loads(Path(self.exclude_sample_ids_path).read_text(encoding="utf-8"))
            items = raw_ex.get("items", raw_ex) if isinstance(raw_ex, dict) else raw_ex
            exclude_ids = {
                (x["sample_id"] if isinstance(x, dict) else str(x))
                for x in items
            }

        using_hf_dataset = False
        if self.is_manifest_jsonl:
            full_ds = OCRDataset.from_manifest_jsonl(self.dataset_root)
        elif (Path(self.dataset_root) / "data").is_dir():
            full_ds = OCRDataset.from_hf_local_mirror(
                self.dataset_root,
                gold_only=self.gold_only,
                quality_flags_path=self.quality_flags_path,
                exclude_sample_ids=exclude_ids,
            )
        else:
            using_hf_dataset = True
            full_ds = OCRDataset.from_hf_dataset(self.dataset_root, split="train")

        # When explicit test_set_305 exclusion is provided (group-safe in from_hf_local_mirror),
        # or when loading the pre-split HF "train" split, all remaining clean images are train-eligible.
        if exclude_ids or using_hf_dataset:
            train_ds_raw = full_ds
        else:
            train_ds_raw = full_ds.filter_split("train")
            if len(train_ds_raw) == 0:
                train_ds_raw = full_ds

        if self.max_train_lines is not None and self.max_train_lines > 0:
            filtered = train_ds_raw.filter_max_lines(self.max_train_lines)
            if len(filtered) > 0:
                train_ds_raw = filtered

        eval_specs: list[TaskSpec] = []
        test_rl: OCRRLDataset | None = None
        if self.eval_manifest_path and Path(self.eval_manifest_path).exists():
            eval_specs = load_eval_manifest(self.eval_manifest_path)
            # If any eval_spec image_path doesn't exist locally (e.g. portable HF manifest), resolve by sample_id
            if any(not Path(sp.image_path).exists() for sp in eval_specs):
                test_lookup = {s.sample_id: str(s.image_path) for s in full_ds.samples}
                if using_hf_dataset:
                    try:
                        hf_test = OCRDataset.from_hf_dataset(self.dataset_root, split="test")
                        test_lookup.update({s.sample_id: str(s.image_path) for s in hf_test.samples})
                    except Exception:
                        pass
                for sp in eval_specs:
                    if not Path(sp.image_path).exists() and sp.sample_id in test_lookup:
                        sp.image_path = test_lookup[sp.sample_id]
            test_rl = OCRRLDataset(
                dataset=full_ds,
                batch_size=self.eval_batch_size,
                group_size=1,
                num_batches=1,
                seed=self.seed,
                model_name=self.model_name,
                renderer_name=self.renderer_name,
                thinking_effort=self.eval_thinking_effort if self.eval_thinking_effort is not None else self.thinking_effort,
                training_efforts=None,
                max_turns=self.max_turns,
                enable_tools=self.enable_tools,
                single_turn_prob=0.0,
                shape_reward=False,
                reward_scale=1.0,
                tight_grounding_weight=0.0,
                grounding_boost=1.0,
                min_group_reward_std=0.0,
                max_image_side=self.max_image_side,
                max_tool_calls=self.max_tool_calls,
                frozen_specs=eval_specs,
                transcript_log_path=self.eval_transcript_log_path,
                adaptive_rebalance=False,
            )

        train_rl = OCRRLDataset(
            dataset=train_ds_raw,
            batch_size=self.batch_size,
            group_size=self.group_size,
            num_batches=self.num_batches,
            seed=self.seed,
            model_name=self.model_name,
            renderer_name=self.renderer_name,
            thinking_effort=self.thinking_effort,
            training_efforts=self.training_efforts,
            image_complexity_start=self.image_complexity_start,
            image_complexity_end=self.image_complexity_end,
            task_complexity_start=self.task_complexity_start,
            task_complexity_end=self.task_complexity_end,
            task_complexity_std=self.task_complexity_std,
            hard_task_prob=self.hard_task_prob,
            curriculum_window=self.curriculum_window,
            max_turns=self.max_turns,
            enable_tools=self.enable_tools,
            single_turn_prob=self.single_turn_prob,
            shape_reward=self.shape_reward,
            reward_scale=self.reward_scale,
            tight_grounding_weight=self.tight_grounding_weight,
            grounding_boost=self.grounding_boost,
            min_group_reward_std=self.min_group_reward_std,
            max_image_side=self.max_image_side,
            max_tool_calls=self.max_tool_calls,
            adaptive_rebalance=self.adaptive_rebalance,
            eval_transcript_log_path=self.eval_transcript_log_path,
            eval_size=len(eval_specs),
        )

        return train_rl, test_rl
