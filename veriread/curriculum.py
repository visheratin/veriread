"""Two-knob orthogonal CurriculumScheduler: image_complexity (0..1) and task_complexity (0..1)."""
from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass

from .dataset import OCRDataset, OCRSample


@dataclass
class CurriculumState:
    image_complexity: float = 0.25   # [0.0, 1.0]
    task_complexity: float = 0.25    # [0.0, 1.0]
    window: float = 0.22             # sampling spread around target image_complexity
    step: int = 0


class CurriculumScheduler:
    """
    Controls two independent curriculum knobs:
      - `image_complexity` in [0.0, 1.0]: samples images whose precomputed complexity is near this target
        using a smooth Gaussian weight exp(-((c - target) / window)^2).
      - `task_complexity`  in [0.0, 1.0]: passed to TaskGenerator to control task & format difficulty.

    Supports:
      - Manual knob setting (`set_knobs(image_complexity=..., task_complexity=...)`)
      - Deterministic linear ramp (`step_linear(progress)` for progress in 0..1)
      - Reward-adaptive auto-curriculum (`record_reward(r)`: advances whichever knob is lagging when
        rolling mean reward >= target_reward, or eases back if reward collapses).
    """

    def __init__(
        self,
        image_complexity: float = 0.25,
        task_complexity: float = 0.25,
        window: float = 0.22,
        target_reward: float = 0.78,
        min_reward_floor: float = 0.35,
        rolling_n: int = 32,
        step_size: float = 0.05,
    ):
        self.state = CurriculumState(
            image_complexity=max(0.0, min(1.0, image_complexity)),
            task_complexity=max(0.0, min(1.0, task_complexity)),
            window=max(0.05, window),
        )
        self.target_reward = target_reward
        self.min_reward_floor = min_reward_floor
        self.step_size = step_size
        self._rewards: deque[float] = deque(maxlen=rolling_n)
        self._rolling_n = rolling_n

    def set_knobs(
        self,
        image_complexity: float | None = None,
        task_complexity: float | None = None,
        window: float | None = None,
    ) -> CurriculumState:
        if image_complexity is not None:
            self.state.image_complexity = max(0.0, min(1.0, float(image_complexity)))
        if task_complexity is not None:
            self.state.task_complexity = max(0.0, min(1.0, float(task_complexity)))
        if window is not None:
            self.state.window = max(0.05, float(window))
        return self.state

    def step_linear(
        self,
        progress: float,
        img_range: tuple[float, float] = (0.15, 0.95),
        task_range: tuple[float, float] = (0.15, 0.95),
    ) -> CurriculumState:
        p = max(0.0, min(1.0, float(progress)))
        self.state.image_complexity = img_range[0] + p * (img_range[1] - img_range[0])
        self.state.task_complexity = task_range[0] + p * (task_range[1] - task_range[0])
        return self.state

    def record_reward(self, reward: float) -> CurriculumState:
        self._rewards.append(float(reward))
        self.state.step += 1
        if len(self._rewards) < self._rolling_n:
            return self.state
        avg_r = sum(self._rewards) / len(self._rewards)
        if avg_r >= self.target_reward:
            # Alternate advancing the lower knob first so both axes stay balanced
            if self.state.task_complexity <= self.state.image_complexity:
                self.state.task_complexity = min(1.0, self.state.task_complexity + self.step_size)
            else:
                self.state.image_complexity = min(1.0, self.state.image_complexity + self.step_size)
            self._rewards.clear()
        elif avg_r < self.min_reward_floor:
            if self.state.task_complexity >= self.state.image_complexity:
                self.state.task_complexity = max(0.05, self.state.task_complexity - self.step_size)
            else:
                self.state.image_complexity = max(0.05, self.state.image_complexity - self.step_size)
            self._rewards.clear()
        return self.state

    def sample_image(
        self,
        dataset: OCRDataset,
        rng: random.Random,
        image_complexity: float | None = None,
        stratified_by_code: bool = True,
    ) -> OCRSample:
        if len(dataset) == 0:
            raise ValueError("Cannot sample from an empty OCRDataset")
        target = self.state.image_complexity if image_complexity is None else max(0.0, min(1.0, float(image_complexity)))
        w = self.state.window
        pool = dataset.samples
        if stratified_by_code:
            by_code = getattr(dataset, "_by_code_cache", None)
            if by_code is None:
                by_code = {}
                for s in dataset.samples:
                    by_code.setdefault(s.code, []).append(s)
                setattr(dataset, "_by_code_cache", by_code)
            if len(by_code) > 1:
                chosen_code = rng.choice(list(by_code.keys()))
                pool = by_code[chosen_code]
        weights = [math.exp(-(((s.complexity.score - target) / w) ** 2)) + 1e-4 for s in pool]
        return rng.choices(pool, weights=weights, k=1)[0]
