"""Gym-style MultiTurnOCREnv supporting crop/zoom/rotate/enhance tools, curriculum knobs, and frozen eval manifests."""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from PIL import Image

from .curriculum import CurriculumScheduler
from .dataset import OCRDataset, OCRSample
from .formats import OutputFormat
from .rewards import RewardBreakdown, RewardEngine
from .tasks import TaskGenerator, TaskSpec, TaskType, sync_task_pixel_size
from .tools import TOOL_SCHEMAS, TOOL_SYSTEM_PROMPT, VisualToolExecutor, encode_pil_data_url, parse_tool_calls


@dataclass
class Observation:
    """Observation returned by reset() and step()."""
    task_id: str
    turn: int
    max_turns: int
    system_prompt: str
    user_prompt: str
    image_data_url: str | None
    image_path: str | None
    tools: list[dict[str, Any]]
    tool_feedback: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class StepResult:
    observation: Observation | None
    reward: float
    terminated: bool
    truncated: bool
    info: dict[str, Any]


class MultiTurnOCREnv:
    """
    Standalone, framework-agnostic multi-turn OCR RL environment.

    Episode flow:
      1. `obs = env.reset(seed=..., image_complexity=..., task_complexity=...)`
         Returns the initial image + task prompt + tool schemas.
      2. `res = env.step(action)`
         - If `action` contains tool call(s) (`crop_zoom`, `rotate_view`, `enhance_view`, `grid_overlay`)
           and `turn < max_turns`: executes tools, returns new cropped/rotated/enhanced image(s)
           with `reward=0.0, terminated=False`.
         - Otherwise: scores the final answer via `RewardEngine`, updates `CurriculumScheduler` (if enabled),
           and returns `reward in [0, 1], terminated=True` with full decomposed reward breakdown in `info`.
    """

    def __init__(
        self,
        dataset: OCRDataset,
        scheduler: CurriculumScheduler | None = None,
        task_generator: TaskGenerator | None = None,
        reward_engine: RewardEngine | None = None,
        max_turns: int = 5,
        enable_tools: bool = True,
        auto_curriculum: bool = False,
        max_image_side: int = 1600,
        prompt_split: Literal["train", "eval", "all"] = "train",
        max_tool_calls: int | None = None,
    ):
        self.dataset = dataset
        self.scheduler = scheduler or CurriculumScheduler()
        self.task_generator = task_generator or TaskGenerator(dataset=dataset, prompt_split=prompt_split)
        self.reward_engine = reward_engine or RewardEngine()
        self.max_turns = max(1, int(max_turns))
        self.enable_tools = enable_tools
        self.auto_curriculum = auto_curriculum
        self.max_image_side = max_image_side
        self.max_tool_calls = int(max_tool_calls) if max_tool_calls is not None else None

        self._task: TaskSpec | None = None
        self._executor: VisualToolExecutor | None = None
        self._turn: int = 0
        self._tool_calls_used: int = 0
        self._done: bool = True

    @property
    def current_task(self) -> TaskSpec | None:
        return self._task

    def reset(
        self,
        seed: int | None = None,
        image_complexity: float | None = None,
        task_complexity: float | None = None,
        task_type: TaskType | None = None,
        output_format: OutputFormat | None = None,
        sample: OCRSample | None = None,
        task_spec: TaskSpec | None = None,
    ) -> Observation:
        rng = random.Random(seed)
        if task_spec is not None:
            self._task = task_spec
        else:
            chosen = sample or self.scheduler.sample_image(self.dataset, rng, image_complexity=image_complexity)
            tc = self.scheduler.state.task_complexity if task_complexity is None else float(task_complexity)
            self._task = self.task_generator.generate(
                chosen,
                task_complexity=tc,
                rng=rng,
                forced_task_type=task_type,
                forced_format=output_format,
            )

        self._executor = VisualToolExecutor(
            self._task.image_path,
            image_transform=self._task.image_transform,
        )
        ow, oh = self._executor.orig_size
        if max(ow, oh) > self.max_image_side:
            sc = self.max_image_side / float(max(ow, oh))
            sent_size = (max(1, int(round(ow * sc))), max(1, int(round(oh * sc))))
        else:
            sent_size = (ow, oh)
        self._task = sync_task_pixel_size(self._task, sent_size)
        self._turn = 0
        self._tool_calls_used = 0
        self._done = False

        init_url = encode_pil_data_url(self._executor.orig_image, max_side=self.max_image_side)

        tools_enabled = (
            self.enable_tools
            and self.max_turns > 1
            and (self.max_tool_calls is None or self.max_tool_calls > 0)
        )
        sys_prompt = TOOL_SYSTEM_PROMPT if tools_enabled else "You are a precise OCR and visual document analysis engine. Follow the output format strictly."
        return Observation(
            task_id=self._task.task_id,
            turn=0,
            max_turns=self.max_turns,
            system_prompt=sys_prompt,
            user_prompt=self._task.prompt,
            image_data_url=init_url,
            image_path=self._task.image_path,
            tools=TOOL_SCHEMAS if tools_enabled else [],
            metadata={
                "code": self._task.code,
                "sample_id": self._task.sample_id,
                "task_type": self._task.task_type,
                "output_format": self._task.output_format,
                "image_complexity": self._task.image_complexity,
                "task_complexity": self._task.task_complexity,
                "image_transform": self._task.image_transform,
            },
        )

    def step(self, action: str | dict[str, Any]) -> StepResult:
        if self._done or self._task is None or self._executor is None:
            raise RuntimeError("Episode is finished; call reset() first.")

        self._turn += 1
        tools_enabled = (
            self.enable_tools
            and self.max_turns > 1
            and (self.max_tool_calls is None or self.max_tool_calls > 0)
        )
        tool_calls = parse_tool_calls(action) if tools_enabled else []
        budget_remaining = (
            max(0, self.max_tool_calls - self._tool_calls_used)
            if self.max_tool_calls is not None
            else 3
        )

        # Multi-turn visual tool execution
        if tool_calls and self._turn < self.max_turns and budget_remaining > 0:
            feedback: list[dict[str, Any]] = []
            last_img_url: str | None = None
            for tc in tool_calls[: min(3, budget_remaining)]:  # cap parallel calls per turn at 3 and remaining budget
                res = self._executor.execute(tc, turn=self._turn)
                self._tool_calls_used += 1
                if res.image_data_url:
                    last_img_url = res.image_data_url
                feedback.append({
                    "call_id": tc.call_id,
                    "name": tc.name,
                    "ok": res.ok,
                    "message": res.message,
                    "image_data_url": res.image_data_url,
                })
            is_final_turn = (self._turn >= self.max_turns - 1) or (
                self.max_tool_calls is not None and self._tool_calls_used >= self.max_tool_calls
            )
            next_prompt = (
                "FINAL TURN: Tool calls are now disabled. Return ONLY your final answer in the exact requested format."
                if is_final_turn
                else f"Turn {self._turn}/{self.max_turns - 1} tool output received. Call another tool if needed, or return ONLY your final answer now."
            )
            obs = Observation(
                task_id=self._task.task_id,
                turn=self._turn,
                max_turns=self.max_turns,
                system_prompt=TOOL_SYSTEM_PROMPT,
                user_prompt=next_prompt,
                image_data_url=last_img_url,
                image_path=None,
                tools=[] if is_final_turn else TOOL_SCHEMAS,
                tool_feedback=feedback,
                metadata={"tool_calls_used": self._tool_calls_used, "is_final_turn": is_final_turn},
            )
            return StepResult(
                observation=obs,
                reward=0.0,
                terminated=False,
                truncated=False,
                info={"tool_calls_executed": len(feedback), "tool_calls_used": self._tool_calls_used},
            )

        # Final answer evaluation (or truncated because model kept calling tools on last turn / past budget)
        self._done = True
        truncated = bool(tool_calls) and (self._turn >= self.max_turns or budget_remaining <= 0)
        raw_answer = "" if truncated else (str(action.get("content") or "") if isinstance(action, dict) else str(action or ""))

        rb: RewardBreakdown = self.reward_engine.score(
            self._task,
            raw_answer,
            tool_calls_used=self._tool_calls_used,
            truncated=truncated,
            tool_history=self._executor.history,
        )
        if self.auto_curriculum:
            self.scheduler.record_reward(rb.total)

        return StepResult(
            observation=None,
            reward=rb.total,
            terminated=not truncated,
            truncated=truncated,
            info={
                "task_id": self._task.task_id,
                "task_type": self._task.task_type,
                "output_format": self._task.output_format,
                "image_complexity": self._task.image_complexity,
                "task_complexity": self._task.task_complexity,
                "image_transform": self._task.image_transform,
                "turns_used": self._turn,
                "tool_calls_used": self._tool_calls_used,
                "reward_breakdown": rb.to_dict(),
            },
        )


def build_eval_manifest(
    dataset: OCRDataset,
    out_path: str | Path,
    n_tasks: int = 200,
    seed: int = 42,
    complexity_grid: list[tuple[float, float]] | None = None,
) -> list[TaskSpec]:
    """Generate a frozen, deterministic evaluation manifest across (image_complexity, task_complexity) cells."""
    rng = random.Random(seed)
    grid = complexity_grid or [
        (0.20, 0.20), (0.50, 0.45), (0.75, 0.70), (0.90, 0.90),
        (0.25, 0.85), (0.85, 0.25),
    ]
    sched = CurriculumScheduler(window=0.20)
    gen = TaskGenerator(dataset=dataset, prompt_split="eval")
    specs: list[TaskSpec] = []
    for i in range(n_tasks):
        ic, tc = grid[i % len(grid)]
        sample = sched.sample_image(dataset, rng, image_complexity=ic)
        specs.append(gen.generate(sample, task_complexity=tc, rng=rng))
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for sp in specs:
            f.write(json.dumps(sp.to_manifest_dict(), ensure_ascii=False) + "\n")
    return specs


def load_eval_manifest(manifest_path: str | Path) -> list[TaskSpec]:
    return [
        TaskSpec.from_manifest_dict(json.loads(line))
        for line in open(manifest_path, encoding="utf-8")
        if line.strip()
    ]
