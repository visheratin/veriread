"""Multi-turn rollout runner for OpenRouter / OpenAI-compatible vision models (e.g. Inkling-2-mini)."""
from __future__ import annotations

import json
import os
import urllib.request
from typing import Any

from ..env import MultiTurnOCREnv, StepResult
from ..tasks import TaskSpec


def run_episode_openrouter(
    env: MultiTurnOCREnv,
    model: str = "thinkingmachines/inkling-2-mini",
    api_url: str = "https://openrouter.ai/api/v1/chat/completions",
    api_key_env: str = "OPENROUTER_API_KEY",
    seed: int | None = None,
    image_complexity: float | None = None,
    task_complexity: float | None = None,
    task_spec: TaskSpec | None = None,
    max_tokens: int = 8192,
    temperature: float = 0.0,
    timeout: int = 120,
) -> dict[str, Any]:
    """Run one complete multi-turn episode (including crop/zoom/rotate tool calls) against an OpenAI-compat VLM."""
    key = os.environ.get(api_key_env)
    if not key:
        raise RuntimeError(f"Missing {api_key_env}")

    obs = env.reset(
        seed=seed,
        image_complexity=image_complexity,
        task_complexity=task_complexity,
        task_spec=task_spec,
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": obs.system_prompt},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": obs.user_prompt},
                {"type": "image_url", "image_url": {"url": obs.image_data_url}},
            ],
        },
    ]

    total_in = total_out = 0
    total_cost = 0.0
    transcript: list[dict[str, Any]] = []
    last_res: StepResult | None = None

    while True:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if obs.tools and obs.turn < obs.max_turns - 1:
            payload["tools"] = obs.tools
            payload["tool_choice"] = "auto"

        req = urllib.request.Request(
            api_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {key}",
            },
        )
        with urllib.request.urlopen(req, timeout=timeout) as r:
            resp = json.loads(r.read())

        usage = resp.get("usage") or {}
        total_in += int(usage.get("prompt_tokens") or 0)
        total_out += int(usage.get("completion_tokens") or 0)
        if usage.get("cost") is not None:
            total_cost += float(usage["cost"])

        msg = (resp.get("choices") or [{}])[0].get("message") or {}
        transcript.append({"turn": obs.turn, "assistant": msg})
        messages.append(msg)

        res = env.step(msg)
        last_res = res
        if res.terminated or res.truncated or res.observation is None:
            break

        obs = res.observation
        # Append tool feedback messages + returned cropped/rotated/enhanced images
        for fb in obs.tool_feedback:
            if fb.get("call_id"):
                messages.append({
                    "role": "tool",
                    "tool_call_id": fb["call_id"],
                    "content": fb["message"],
                })
            user_parts: list[dict[str, Any]] = [{"type": "text", "text": f"{fb['message']}\n{obs.user_prompt}"}]
            if fb.get("image_data_url"):
                user_parts.append({"type": "image_url", "image_url": {"url": fb["image_data_url"]}})
            messages.append({"role": "user", "content": user_parts})

    from ..rl_hygiene import build_turn_loss_masks, compute_trajectory_hygiene

    out = {
        "model": model,
        "reward": last_res.reward if last_res else 0.0,
        "terminated": last_res.terminated if last_res else False,
        "truncated": last_res.truncated if last_res else True,
        "info": last_res.info if last_res else {},
        "in_tokens": total_in,
        "out_tokens": total_out,
        "cost_usd": round(total_cost, 6),
        "turns": len(transcript),
        "messages": messages,
        "loss_mask_plan": build_turn_loss_masks(messages),
    }
    out["hygiene"] = compute_trajectory_hygiene(out)
    return out
