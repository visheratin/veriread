"""Thin adapter for TRL GRPOTrainer / batch reward scoring."""
from __future__ import annotations

from typing import Any, Callable

from ..rewards import RewardEngine
from ..tasks import TaskSpec


def make_trl_reward_fn(engine: RewardEngine | None = None) -> Callable[..., list[float]]:
    """
    Return a TRL-compatible `reward_func(completions, task_spec, ...)` that scores a batch
    of model completions against their serialized `TaskSpec` dicts.
    """
    eng = engine or RewardEngine()

    def reward_func(
        completions: list[Any],
        task_spec: list[dict[str, Any] | TaskSpec],
        tool_calls_used: list[int] | None = None,
        **kwargs: Any,
    ) -> list[float]:
        rewards: list[float] = []
        for idx, (comp, raw_spec) in enumerate(zip(completions, task_spec)):
            spec = raw_spec if isinstance(raw_spec, TaskSpec) else TaskSpec.from_manifest_dict(raw_spec)
            if isinstance(comp, list) and comp and isinstance(comp[-1], dict):
                text = str(comp[-1].get("content") or "")
            elif isinstance(comp, dict):
                text = str(comp.get("content") or "")
            else:
                text = str(comp or "")
            tc = tool_calls_used[idx] if tool_calls_used and idx < len(tool_calls_used) else 0
            rewards.append(eng.score(spec, text, tool_calls_used=tc).total)
        return rewards

    return reward_func
