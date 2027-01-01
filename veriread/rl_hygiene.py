"""Training-side multi-turn RL hygiene: observation loss masking, over-turn masking, loop detection, and async rollouts."""
from __future__ import annotations

import asyncio
import json
import os
import re
import urllib.request
from collections import Counter
from typing import TYPE_CHECKING, Any

from .tasks import TaskSpec

if TYPE_CHECKING:
    from .env import MultiTurnOCREnv, StepResult


_CONSEC_REPEAT_RE = re.compile(r"(.{16,80}?)\1{4,}", re.DOTALL)
_FENCE_ONLY_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)


def _has_repeated_json_items(node: Any) -> bool:
    if isinstance(node, list):
        if len(node) >= 8 and any(isinstance(x, (dict, str)) for x in node):
            ser = [json.dumps(x, sort_keys=True, ensure_ascii=False) for x in node]
            _, cnt = Counter(ser).most_common(1)[0]
            if cnt >= 6 and (cnt / len(ser)) >= 0.50:
                return True
        return any(_has_repeated_json_items(x) for x in node if isinstance(x, (dict, list)))
    if isinstance(node, dict):
        return any(_has_repeated_json_items(v) for v in node.values() if isinstance(v, (dict, list)))
    return False


def detect_repetition_loop(text: str, is_structured_json: bool = False) -> tuple[bool, float]:
    """
    Fast, deterministic detector for degenerate VLM decoding / repetition loops.
    Returns `(is_loop, penalty_magnitude)` where penalty_magnitude is in [0.0, 0.25].
    Avoids false positives on legitimate multi-line JSON boilerplate.
    """
    s = (text or "").strip()
    if len(s) < 120:
        return False, 0.0

    # 1. Consecutive identical chunk repetition (works for both JSON and plain text)
    # Ignore pure punctuation/separator runs (dot leaders, underscores, dashes, rules).
    for m in _CONSEC_REPEAT_RE.finditer(s):
        chunk = m.group(1)
        if re.search(r"[^\W_]", chunk):
            return True, 0.20

    if is_structured_json:
        # For JSON outputs, only flag if identical non-trivial lines repeat heavily AND it's not valid JSON
        # or if identical JSON objects/strings repeat >= 6 times (>=50% of items).
        m_fence = _FENCE_ONLY_RE.match(s)
        s_json = m_fence.group(1) if m_fence else s
        try:
            obj = json.loads(s_json)
            if _has_repeated_json_items(obj):
                return True, 0.20
            return False, 0.0
        except Exception:
            # Truncated / broken JSON with runaway loop falls through to text checks
            pass

    # 2. Repeated identical non-trivial lines (>= 6 identical lines comprising >= 50% of all lines)
    lines = [ln.strip() for ln in s.splitlines() if len(ln.strip()) >= 8]
    if len(lines) >= 8:
        _, cnt = Counter(lines).most_common(1)[0]
        if cnt >= 6 and (cnt / len(lines)) >= 0.50:
            return True, min(0.25, 0.12 + 0.02 * (cnt - 5))

    # 3. Token 4-gram collapse on long plain-text outputs
    toks = re.findall(r"\S+", s.lower())
    if len(toks) >= 100:
        ngrams = [tuple(toks[i : i + 4]) for i in range(len(toks) - 3)]
        unique_ratio = len(set(ngrams)) / len(ngrams)
        if unique_ratio < 0.18:
            return True, 0.20

    return False, 0.0


def build_turn_loss_masks(
    messages: list[dict[str, Any]],
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    """
    Build multi-turn RL observation loss masks so policy gradients ONLY flow through assistant turns
    (`loss_mask = 1`) and NEVER through system prompts, user prompts, or tool outputs/crops (`loss_mask = 0`).

    Works both framework-agnostically (returns per-turn `turn_masks`) and with any HuggingFace-style
    `tokenizer` (returns concatenated `input_ids` and token-level `loss_mask`).
    """
    turn_masks: list[dict[str, Any]] = []
    template_msgs: list[dict[str, Any]] = []
    for idx, msg in enumerate(messages):
        role = str(msg.get("role") or "")
        is_trainable = role == "assistant"
        content = msg.get("content")
        if isinstance(content, list):
            text_parts = [str(p.get("text") or "") for p in content if isinstance(p, dict) and p.get("type") == "text"]
            text_repr = "\n".join(text_parts)
            has_image = any(isinstance(p, dict) and p.get("type") == "image_url" for p in content)
        else:
            text_repr = str(content or "")
            has_image = False
        if msg.get("tool_calls"):
            text_repr = (text_repr + "\n" + json.dumps(msg["tool_calls"], ensure_ascii=False)).strip()
        turn_masks.append({
            "turn_idx": idx,
            "role": role,
            "loss_mask": 1 if is_trainable else 0,
            "has_image": has_image,
            "char_len": len(text_repr),
            "text": text_repr,
        })
        t_msg: dict[str, Any] = {"role": role, "content": text_repr}
        if msg.get("tool_call_id"):
            t_msg["tool_call_id"] = msg["tool_call_id"]
        template_msgs.append(t_msg)

    out: dict[str, Any] = {
        "turn_masks": turn_masks,
        "trainable_turns": sum(1 for t in turn_masks if t["loss_mask"] == 1),
        "masked_observation_turns": sum(1 for t in turn_masks if t["loss_mask"] == 0),
    }

    if tokenizer is not None:
        used_chat_template = False
        if (
            template_msgs
            and hasattr(tokenizer, "apply_chat_template")
            and getattr(tokenizer, "chat_template", None)
        ):
            try:
                input_ids: list[int] = []
                loss_mask: list[int] = []
                prev_ids: list[int] = []
                monotonic = True
                for idx, tm in enumerate(turn_masks):
                    cur_ids = list(
                        tokenizer.apply_chat_template(
                            template_msgs[: idx + 1],
                            tokenize=True,
                            add_generation_prompt=False,
                        )
                    )
                    if len(cur_ids) < len(prev_ids) or cur_ids[: len(prev_ids)] != prev_ids:
                        monotonic = False
                        break
                    if tm["loss_mask"] == 1 and idx > 0:
                        try:
                            prompt_ids = list(
                                tokenizer.apply_chat_template(
                                    template_msgs[:idx],
                                    tokenize=True,
                                    add_generation_prompt=True,
                                )
                            )
                        except Exception:
                            prompt_ids = prev_ids
                        if (
                            len(prompt_ids) >= len(prev_ids)
                            and len(prompt_ids) <= len(cur_ids)
                            and cur_ids[: len(prompt_ids)] == prompt_ids
                        ):
                            hdr_delta = prompt_ids[len(prev_ids) :]
                            gen_delta = cur_ids[len(prompt_ids) :]
                            input_ids.extend(hdr_delta)
                            loss_mask.extend([0] * len(hdr_delta))
                            input_ids.extend(gen_delta)
                            loss_mask.extend([1] * len(gen_delta))
                        else:
                            delta = cur_ids[len(prev_ids) :]
                            input_ids.extend(delta)
                            loss_mask.extend([1] * len(delta))
                    else:
                        delta = cur_ids[len(prev_ids) :]
                        input_ids.extend(delta)
                        loss_mask.extend([tm["loss_mask"]] * len(delta))
                    prev_ids = cur_ids
                if monotonic:
                    out["input_ids"] = input_ids
                    out["loss_mask"] = loss_mask
                    used_chat_template = True
            except Exception:
                used_chat_template = False

        if not used_chat_template:
            input_ids = []
            loss_mask = []
            for tm in turn_masks:
                toks = tokenizer.encode(tm["text"], add_special_tokens=False)
                input_ids.extend(toks)
                loss_mask.extend([tm["loss_mask"]] * len(toks))
            out["input_ids"] = input_ids
            out["loss_mask"] = loss_mask

    return out


def compute_trajectory_hygiene(
    episode: dict[str, Any],
    mask_overturn: bool = True,
) -> dict[str, Any]:
    """
    Compute Mini-o3 / veRL-style trajectory hygiene flags:
      - `train_mask`: 0.0 if truncated/over-turn (when `mask_overturn=True`), else 1.0
      - `overturn_truncated`: whether the episode hit max_turns without producing a final answer
      - `repetition_loop`: whether the final response triggered the repetition-loop detector
      - `tool_calls_used`: total tool calls executed
      - `reward`: final scalar reward
    """
    truncated = bool(episode.get("truncated", False))
    info = episode.get("info") or {}
    rb = info.get("reward_breakdown") or {}
    details = rb.get("details") or {}
    rep_loop = bool(details.get("repetition_loop", False))
    train_mask = 0.0 if (mask_overturn and truncated) else 1.0
    return {
        "train_mask": train_mask,
        "overturn_truncated": truncated,
        "repetition_loop": rep_loop,
        "tool_calls_used": int(info.get("tool_calls_used", 0)),
        "turns": int(episode.get("turns", 0)),
        "reward": float(episode.get("reward", 0.0)),
    }


WHOLE_IMAGE_GROUNDING_TASKS: frozenset[str] = frozenset(
    {"grounded_ocr", "strict_schema_ocr", "filtered_ocr"}
)


def build_grounding_task_boosts(grounding_boost: float = 1.0) -> dict[str, float]:
    """Return per-task sampling multipliers emphasizing whole-image grounding tasks."""
    b = float(grounding_boost)
    if b <= 1.0:
        return {}
    return {
        "grounded_ocr": b,
        "strict_schema_ocr": max(1.0, round(b * 0.85, 3)),
    }


def apply_tight_grounding_training_reward(
    rb: Any,
    task_type: str,
    *,
    tight_grounding_weight: float = 0.0,
) -> float:
    """Sharpen RL training reward on whole-image grounding tasks using convex, bloat-penalized per-line IoU.

    Leaves eval `rb.total` / `rb.base_total` untouched so benchmark scores stay apples-to-apples comparable.
    On whole-image geometry tasks (`grounded_ocr`, `strict_schema_ocr`, `filtered_ocr` with `tight_poly_iou`
    in `rb.details`), blends `(1 - w) * base_total + w * tight_poly_iou` before applying tool/length penalties.
    """
    w = max(0.0, min(1.0, float(tight_grounding_weight)))
    raw_total = float(getattr(rb, "total", 0.0))
    if w <= 0.0 or task_type not in WHOLE_IMAGE_GROUNDING_TASKS:
        return raw_total
    det = getattr(rb, "details", None) or {}
    if "tight_poly_iou" not in det:
        return raw_total
    base = max(0.0, min(1.0, float(getattr(rb, "base_total", raw_total))))
    if base <= 0.0:
        return max(0.0, min(1.0, raw_total))
    tight_iou = max(0.0, min(1.0, float(det["tight_poly_iou"])))
    blended_base = (1.0 - w) * base + w * tight_iou
    tool_bonus = float(getattr(rb, "tool_bonus", 0.0))
    len_pen = float(getattr(rb, "length_penalty", 0.0))
    return max(0.0, min(1.0, blended_base + tool_bonus + len_pen))


def _sync_chat_completion(
    api_url: str,
    api_key: str,
    payload: dict[str, Any],
    timeout: int = 120,
) -> dict[str, Any]:
    req = urllib.request.Request(
        api_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


async def run_episode_async(
    env: MultiTurnOCREnv,
    model: str,
    api_url: str = "https://openrouter.ai/api/v1/chat/completions",
    api_key_env: str = "OPENROUTER_API_KEY",
    seed: int | None = None,
    image_complexity: float | None = None,
    task_complexity: float | None = None,
    task_spec: TaskSpec | None = None,
    max_tokens: int = 8192,
    temperature: float = 0.0,
    timeout: int = 120,
    mask_overturn: bool = True,
) -> dict[str, Any]:
    """Async multi-turn rollout for OpenAI-compatible VLM servers (vLLM, SGLang, OpenRouter) with RL hygiene metadata."""
    key = os.environ.get(api_key_env, "EMPTY")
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
    turns = 0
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

        resp = await asyncio.to_thread(_sync_chat_completion, api_url, key, payload, timeout)
        usage = resp.get("usage") or {}
        total_in += int(usage.get("prompt_tokens") or 0)
        total_out += int(usage.get("completion_tokens") or 0)
        if usage.get("cost") is not None:
            total_cost += float(usage["cost"])

        msg = (resp.get("choices") or [{}])[0].get("message") or {}
        turns += 1
        messages.append(msg)

        res = env.step(msg)
        last_res = res
        if res.terminated or res.truncated or res.observation is None:
            break

        obs = res.observation
        raw_tcs = msg.get("tool_calls") if isinstance(msg, dict) else None
        if isinstance(raw_tcs, list) and raw_tcs:
            fb_by_id = {str(fb["call_id"]): fb for fb in obs.tool_feedback if fb.get("call_id")}
            unmatched_fbs = [fb for fb in obs.tool_feedback if not fb.get("call_id")]
            for tc in raw_tcs:
                tc_id = str((tc or {}).get("id") or "")
                if tc_id and tc_id in fb_by_id:
                    fb_msg = fb_by_id[tc_id]["message"]
                elif not tc_id and unmatched_fbs:
                    fb_msg = unmatched_fbs.pop(0)["message"]
                else:
                    fb_msg = "Skipped (tool call cap reached)."
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "content": fb_msg,
                })

        summary_msgs = [fb["message"] for fb in obs.tool_feedback if fb.get("message")]
        combined_text = "\n".join([*summary_msgs, obs.user_prompt]).strip()
        user_parts: list[dict[str, Any]] = [{"type": "text", "text": combined_text}]
        for fb in obs.tool_feedback:
            if fb.get("image_data_url"):
                user_parts.append({"type": "image_url", "image_url": {"url": fb["image_data_url"]}})
        messages.append({"role": "user", "content": user_parts})

    episode = {
        "model": model,
        "reward": last_res.reward if last_res else 0.0,
        "terminated": last_res.terminated if last_res else False,
        "truncated": last_res.truncated if last_res else True,
        "info": last_res.info if last_res else {},
        "in_tokens": total_in,
        "out_tokens": total_out,
        "cost_usd": round(total_cost, 6),
        "turns": turns,
        "messages": messages,
        "loss_mask_plan": build_turn_loss_masks(messages),
    }
    episode["hygiene"] = compute_trajectory_hygiene(episode, mask_overturn=mask_overturn)
    return episode


async def run_batch_rollouts_async(
    env_factory: Any,
    task_specs: list[TaskSpec],
    model: str,
    concurrency: int = 8,
    **kwargs: Any,
) -> list[dict[str, Any]]:
    """Run a batch of independent multi-turn episodes concurrently with bounded concurrency."""
    sem = asyncio.Semaphore(max(1, int(concurrency)))

    async def _one(sp: TaskSpec) -> dict[str, Any]:
        async with sem:
            env = env_factory()
            return await run_episode_async(env, model=model, task_spec=sp, **kwargs)

    return list(await asyncio.gather(*(_one(sp) for sp in task_specs)))
