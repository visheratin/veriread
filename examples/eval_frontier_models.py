#!/usr/bin/env python3
"""
Evaluate frontier VLMs (Gemini 4 Neon/Hydrogen, GPT-6.2-Sol/6.1-Terra) with max reasoning
on the exact frozen `eval_manifest.jsonl` using `MultiTurnOCREnv` (same 9 visual tools,
max_turns=5, and RewardEngine as Tinker RL training).

Supports:
  - Direct Gemini OpenAI-compatible API (`GEMINI_API_KEY`)
  - Direct OpenAI API (`OPENAI_API_KEY`)
  - OpenRouter fallback (`OPENROUTER_API_KEY`) via `--provider openrouter` or `openrouter:<model>`
  - Incremental per-task JSONL saving & automatic resume
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

# Ensure local ocr_rl_env package is importable
_PKG_ROOT = Path(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from veriread import MultiTurnOCREnv, OCRDataset, load_eval_manifest  # noqa: E402
from veriread.tasks import TaskSpec  # noqa: E402
from veriread.tools import TOOL_SCHEMAS  # noqa: E402

# Dec 2026 standard rates ($ per 1M input / output tokens); Batch API is 0.5x
MODEL_PRICING: dict[str, tuple[float, float]] = {
    "gemini-4-carbon": (4.00, 20.00),
    "google/gemini-4-carbon": (4.00, 20.00),
    "gemini-4-neon": (3.00, 15.00),
    "google/gemini-4-neon": (3.00, 15.00),
    "gemini-4-hydrogen": (1.50, 7.50),
    "google/gemini-4-hydrogen": (1.50, 7.50),
    "gemini-helium": (1.50, 7.50),
    "gemini-3.8-flash": (0.75, 3.75),
    "gpt-6.3-astra": (8.00, 40.00),
    "openai/gpt-6.3-astra": (8.00, 40.00),
    "gpt-6.2-sol": (2.00, 10.00),
    "openai/gpt-6.2-sol": (2.00, 10.00),
    "gpt-6.1-terra": (1.00, 5.00),
    "openai/gpt-6.1-terra": (1.00, 5.00),
}


def _resolve_endpoint(model: str, provider: str = "auto") -> tuple[str, str, str, str]:
    """Return (url, api_key, wire_model, resolved_provider)."""
    if model.startswith("openrouter:"):
        wire = model.split("openrouter:", 1)[1]
        return "https://openrouter.ai/api/v1/chat/completions", os.environ["OPENROUTER_API_KEY"], wire, "openrouter"
    if provider == "openrouter":
        wire = model if "/" in model else (f"google/{model}" if model.startswith("gemini") else f"openai/{model}")
        return "https://openrouter.ai/api/v1/chat/completions", os.environ["OPENROUTER_API_KEY"], wire, "openrouter"
    if model.startswith("gemini"):
        return (
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
            os.environ.get("GEMINI_API_KEY_PAID") or os.environ["GEMINI_API_KEY"],
            model,
            "gemini",
        )
    return (
        "https://api.openai.com/v1/chat/completions",
        os.environ.get("OPENAI_API_KEY_EVAL") or os.environ["OPENAI_API_KEY"],
        model,
        "openai",
    )


def _call_chat(
    url: str,
    api_key: str,
    wire_model: str,
    resolved_provider: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    reasoning_effort: str = "xhigh",
    max_tokens: int = 32768,
    timeout: int = 300,
    retries: int = 3,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": wire_model,
        "messages": messages,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"

    if resolved_provider == "openai":
        payload["max_completion_tokens"] = max_tokens
        if reasoning_effort:
            payload["reasoning_effort"] = reasoning_effort
    elif resolved_provider == "gemini":
        payload["max_tokens"] = max_tokens
        if reasoning_effort:
            payload["reasoning_effort"] = reasoning_effort
    else:  # openrouter
        payload["max_tokens"] = max_tokens
        if reasoning_effort:
            payload["reasoning"] = {"effort": reasoning_effort}

    last_err: Exception | None = None
    for attempt in range(retries + 1):
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")
            # Fallback xhigh -> high if model rejects xhigh
            if e.code == 400 and reasoning_effort == "xhigh" and "effort" in err_body.lower():
                reasoning_effort = "high"
                if resolved_provider == "openrouter":
                    payload["reasoning"] = {"effort": "high"}
                else:
                    payload["reasoning_effort"] = "high"
                continue
            last_err = RuntimeError(f"HTTP {e.code}: {err_body[:400]}")
            if e.code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(min(30.0, 2.5 * (2**attempt)))
                continue
            raise last_err
        except Exception as e:
            last_err = e
            if attempt < retries:
                time.sleep(min(20.0, 2.0 * (2**attempt)))
                continue
            raise
    assert last_err is not None
    raise last_err


def _call_openai_responses(
    api_key: str,
    model: str,
    inp: Any,
    tools: list[dict[str, Any]] | None,
    reasoning_effort: str = "xhigh",
    max_tokens: int = 32768,
    previous_response_id: str | None = None,
    instructions: str | None = None,
    timeout: int = 300,
    retries: int = 3,
) -> dict[str, Any]:
    url = "https://api.openai.com/v1/responses"
    payload: dict[str, Any] = {
        "model": model,
        "input": inp,
        "max_output_tokens": max_tokens,
    }
    if instructions:
        payload["instructions"] = instructions
    if previous_response_id:
        payload["previous_response_id"] = previous_response_id
    if reasoning_effort:
        payload["reasoning"] = {"effort": reasoning_effort}
    if tools:
        payload["tools"] = [
            {
                "type": "function",
                "name": t["function"]["name"],
                "description": t["function"]["description"],
                "parameters": t["function"]["parameters"],
            }
            for t in tools
        ]
        payload["tool_choice"] = "auto"

    last_err: Exception | None = None
    for attempt in range(retries + 1):
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")
            if e.code == 400 and reasoning_effort == "xhigh" and "effort" in err_body.lower():
                reasoning_effort = "high"
                payload["reasoning"] = {"effort": "high"}
                continue
            last_err = RuntimeError(f"HTTP {e.code}: {err_body[:400]}")
            if e.code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(min(30.0, 2.5 * (2**attempt)))
                continue
            raise last_err
        except Exception as e:
            last_err = e
            if attempt < retries:
                time.sleep(min(20.0, 2.0 * (2**attempt)))
                continue
            raise
    assert last_err is not None
    raise last_err


def run_single_episode(
    spec: TaskSpec,
    model: str,
    provider: str,
    reasoning_effort: str,
    max_turns: int,
    max_tokens: int,
    enable_tools: bool,
    max_tool_calls: int = 8,
) -> dict[str, Any]:
    url, api_key, wire_model, resolved_provider = _resolve_endpoint(model, provider)
    env = MultiTurnOCREnv(
        dataset=OCRDataset([]),
        max_turns=max_turns,
        enable_tools=enable_tools,
        max_image_side=1600,
        max_tool_calls=max_tool_calls if max_tool_calls > 0 else None,
    )
    obs = env.reset(task_spec=spec)
    cur_obs = obs

    prompt_tokens = 0
    completion_tokens = 0
    t0 = time.time()
    step_res = None
    error_str = ""

    try:
        if resolved_provider == "openai":
            # Use OpenAI /v1/responses API (supports function tools + reasoning_effort=xhigh)
            prev_id: str | None = None
            next_input: Any = [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": obs.user_prompt},
                        {"type": "input_image", "image_url": obs.image_data_url},
                    ],
                }
            ]
            for turn_idx in range(max_turns):
                use_tools = cur_obs.tools if (enable_tools and turn_idx < max_turns - 1 and cur_obs.tools) else None
                resp = _call_openai_responses(
                    api_key=api_key,
                    model=wire_model,
                    inp=next_input,
                    tools=use_tools,
                    reasoning_effort=reasoning_effort,
                    max_tokens=max_tokens,
                    previous_response_id=prev_id,
                    instructions=obs.system_prompt if prev_id is None else None,
                )
                prev_id = resp.get("id")
                usage = resp.get("usage") or {}
                prompt_tokens += int(usage.get("input_tokens") or 0)
                completion_tokens += int(usage.get("output_tokens") or 0)

                text_parts: list[str] = []
                tool_calls: list[dict[str, Any]] = []
                for item in resp.get("output") or []:
                    itype = item.get("type")
                    if itype == "message":
                        for c in item.get("content") or []:
                            if c.get("type") in ("output_text", "text") and c.get("text"):
                                text_parts.append(str(c["text"]))
                    elif itype == "function_call":
                        tool_calls.append({
                            "id": item.get("call_id") or item.get("id") or f"call_{len(tool_calls)}",
                            "type": "function",
                            "function": {
                                "name": item.get("name"),
                                "arguments": item.get("arguments") or "{}",
                            },
                        })
                content = "\n".join(text_parts).strip()
                action: str | dict[str, Any] = {"content": content, "tool_calls": tool_calls} if tool_calls else content
                step_res = env.step(action)
                if step_res.terminated or step_res.truncated or step_res.observation is None:
                    break

                next_obs = step_res.observation
                cur_obs = next_obs
                next_items: list[dict[str, Any]] = []
                if tool_calls:
                    fb_by_id = {fb.get("call_id"): fb for fb in next_obs.tool_feedback if fb.get("call_id")}
                    for tc in tool_calls:
                        tc_id = tc["id"]
                        fb = fb_by_id.get(tc_id)
                        fb_msg = fb["message"] if fb else "Skipped (tool call cap reached)."
                        next_items.append({
                            "type": "function_call_output",
                            "call_id": tc_id,
                            "output": fb_msg,
                        })
                    img_parts = [
                        {"type": "input_image", "image_url": fb["image_data_url"]}
                        for fb in next_obs.tool_feedback
                        if fb.get("image_data_url")
                    ]
                    next_items.append({
                        "role": "user",
                        "content": [{"type": "input_text", "text": next_obs.user_prompt}] + img_parts,
                    })
                else:
                    fb_texts = [f"[{fb['name']}] {fb['message']}" for fb in next_obs.tool_feedback]
                    ucontent: list[dict[str, Any]] = [{"type": "input_text", "text": "\n".join(fb_texts) + "\n\n" + next_obs.user_prompt}]
                    for fb in next_obs.tool_feedback:
                        if fb.get("image_data_url"):
                            ucontent.append({"type": "input_image", "image_url": fb["image_data_url"]})
                    next_items.append({"role": "user", "content": ucontent})
                next_input = next_items
        else:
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
            for turn_idx in range(max_turns):
                use_tools = cur_obs.tools if (enable_tools and turn_idx < max_turns - 1 and cur_obs.tools) else None
                resp = _call_chat(
                    url=url,
                    api_key=api_key,
                    wire_model=wire_model,
                    resolved_provider=resolved_provider,
                    messages=messages,
                    tools=use_tools,
                    reasoning_effort=reasoning_effort,
                    max_tokens=max_tokens,
                )
                usage = resp.get("usage") or {}
                prompt_tokens += int(usage.get("prompt_tokens") or 0)
                completion_tokens += int(usage.get("completion_tokens") or 0)

                choice = (resp.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                content = msg.get("content") or ""
                tool_calls = msg.get("tool_calls") or []

                asst_msg: dict[str, Any] = {"role": "assistant", "content": content}
                if tool_calls:
                    asst_msg["tool_calls"] = tool_calls
                messages.append(asst_msg)

                action = {"content": content, "tool_calls": tool_calls} if tool_calls else content
                step_res = env.step(action)
                if step_res.terminated or step_res.truncated or step_res.observation is None:
                    break

                next_obs = step_res.observation
                cur_obs = next_obs
                img_parts_chat: list[dict[str, Any]] = []
                if tool_calls:
                    fb_by_id = {fb.get("call_id"): fb for fb in next_obs.tool_feedback if fb.get("call_id")}
                    for tc in tool_calls:
                        tc_id = tc.get("id") or "call_0"
                        fb = fb_by_id.get(tc_id)
                        fb_msg = fb["message"] if fb else "Skipped (tool call cap reached)."
                        messages.append({"role": "tool", "tool_call_id": tc_id, "content": fb_msg})
                    for fb in next_obs.tool_feedback:
                        if fb.get("image_data_url"):
                            img_parts_chat.append({"type": "image_url", "image_url": {"url": fb["image_data_url"]}})
                    user_content: list[dict[str, Any]] = [{"type": "text", "text": next_obs.user_prompt}] + img_parts_chat
                    messages.append({"role": "user", "content": user_content})
                else:
                    fb_texts = [f"[{fb['name']}] {fb['message']}" for fb in next_obs.tool_feedback]
                    user_content = [{"type": "text", "text": "\n".join(fb_texts) + "\n\n" + next_obs.user_prompt}]
                    for fb in next_obs.tool_feedback:
                        if fb.get("image_data_url"):
                            user_content.append({"type": "image_url", "image_url": {"url": fb["image_data_url"]}})
                    messages.append({"role": "user", "content": user_content})
    except Exception as e:
        error_str = str(e)

    elapsed = round(time.time() - t0, 2)
    info = step_res.info if step_res is not None else {}
    bd = info.get("reward_breakdown") or info.get("breakdown") or {}
    det = bd.get("details") or {}
    in_rate, out_rate = MODEL_PRICING.get(wire_model, MODEL_PRICING.get(model, (0.0, 0.0)))
    cost_usd = (prompt_tokens * in_rate + completion_tokens * out_rate) / 1_000_000.0
    raw_total = float(step_res.reward) if step_res is not None else 0.0

    return {
        "task_id": spec.task_id,
        "code": spec.code,
        "task_type": spec.task_type,
        "output_format": spec.output_format,
        "model": model,
        "provider": resolved_provider,
        "reasoning_effort": reasoning_effort,
        "error": error_str or None,
        "reward_total": raw_total,
        "reward_base_total": float(bd.get("base_total", raw_total)),
        "reward_format": float(bd.get("format_reward", 0.0)),
        "reward_text": float(bd.get("text_reward", 0.0)),
        "reward_geometry": float(bd.get("geometry_reward", 0.0)),
        "reward_vqa": float(bd.get("vqa_reward", 0.0)),
        "reward_tool_bonus": float(bd.get("tool_bonus", 0.0)),
        "turns_used": int(info.get("turns_used", 0)),
        "tool_calls_used": int(info.get("tool_calls_used", 0)),
        "grounded_tool_hits": int(det.get("grounded_hits", det.get("grounded_tool_hits", info.get("grounded_tool_hits", 0)))),
        "repetition_loop": bool(det.get("repetition_loop", info.get("repetition_loop", False))),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cost_usd": round(cost_usd, 6),
        "elapsed_s": elapsed,
    }


def summarize_results(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [r for r in rows if not r.get("error")]
    n = len(rows)
    m = max(1, len(ok))
    by_task: dict[str, list[dict[str, Any]]] = {}
    by_fmt: dict[str, list[dict[str, Any]]] = {}
    for r in ok:
        by_task.setdefault(r["task_type"], []).append(r)
        by_fmt.setdefault(r["output_format"], []).append(r)

    def avg(xs: list[dict[str, Any]], k: str) -> float:
        return round(sum(float(x.get(k, 0.0)) for x in xs) / max(1, len(xs)), 4)

    return {
        "n_total": n,
        "n_ok": len(ok),
        "n_err": n - len(ok),
        "reward_total": avg(ok, "reward_total"),
        "reward_base_total": avg(ok, "reward_base_total"),
        "reward_format": avg(ok, "reward_format"),
        "reward_text": avg(ok, "reward_text"),
        "reward_geometry": avg(ok, "reward_geometry"),
        "reward_vqa": avg(ok, "reward_vqa"),
        "reward_tool_bonus": avg(ok, "reward_tool_bonus"),
        "turns_used": round(sum(r["turns_used"] for r in ok) / m, 2),
        "tool_calls_used": round(sum(r["tool_calls_used"] for r in ok) / m, 2),
        "grounded_tool_hits": round(sum(r["grounded_tool_hits"] for r in ok) / m, 2),
        "repetition_loop": round(sum(1 for r in ok if r.get("repetition_loop")) / m, 4),
        "prompt_tokens": sum(r["prompt_tokens"] for r in rows),
        "completion_tokens": sum(r["completion_tokens"] for r in rows),
        "cost_usd": round(sum(r["cost_usd"] for r in rows), 4),
        "by_task": {k: {"n": len(v), "total": avg(v, "reward_total"), "text": avg(v, "reward_text"), "geom": avg(v, "reward_geometry"), "fmt": avg(v, "reward_format")} for k, v in sorted(by_task.items())},
        "by_format": {k: {"n": len(v), "total": avg(v, "reward_total"), "fmt": avg(v, "reward_format")} for k, v in sorted(by_fmt.items())},
    }


def _data_url_to_inline_data(data_url: str) -> dict[str, str]:
    """Convert a data:image/...;base64,... URL into Gemini inlineData dict."""
    if data_url.startswith("data:") and ";base64," in data_url:
        header, b64 = data_url.split(";base64,", 1)
        mime = header[5:] or "image/png"
        return {"mimeType": mime, "data": b64}
    return {"mimeType": "image/png", "data": data_url}


def _openai_responses_tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    if not tools:
        return None
    return [
        {
            "type": "function",
            "name": t["function"]["name"],
            "description": t["function"]["description"],
            "parameters": t["function"]["parameters"],
        }
        for t in tools
    ]


def _sanitize_gemini_schema(schema: Any) -> Any:
    """Recursively strip JSON Schema fields rejected by Gemini functionDeclarations."""
    if isinstance(schema, list):
        return [_sanitize_gemini_schema(x) for x in schema]
    if not isinstance(schema, dict):
        return schema
    out: dict[str, Any] = {}
    for k, v in schema.items():
        if k in ("additionalProperties", "$schema", "default"):
            continue
        out[k] = _sanitize_gemini_schema(v)
    return out


def _gemini_tools_payload(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    if not tools:
        return None
    decls = [
        {
            "name": t["function"]["name"],
            "description": t["function"]["description"],
            "parameters": _sanitize_gemini_schema(t["function"]["parameters"]),
        }
        for t in tools
    ]
    return [{"functionDeclarations": decls}]


def _parse_openai_responses_output(resp: dict[str, Any]) -> tuple[str, list[dict[str, Any]], int, int]:
    usage = resp.get("usage") or {}
    in_tok = int(usage.get("input_tokens") or 0)
    out_tok = int(usage.get("output_tokens") or 0)
    text_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    for item in resp.get("output") or []:
        itype = item.get("type")
        if itype == "message":
            for c in item.get("content") or []:
                if c.get("type") in ("output_text", "text") and c.get("text"):
                    text_parts.append(str(c["text"]))
        elif itype == "function_call":
            tool_calls.append({
                "id": item.get("call_id") or item.get("id") or f"call_{len(tool_calls)}",
                "type": "function",
                "function": {
                    "name": item.get("name"),
                    "arguments": item.get("arguments") or "{}",
                },
            })
    return "\n".join(text_parts).strip(), tool_calls, in_tok, out_tok


def _parse_gemini_generate_content_output(
    resp: dict[str, Any],
) -> tuple[str, list[dict[str, Any]], dict[str, Any], int, int]:
    usage = resp.get("usageMetadata") or {}
    in_tok = int(usage.get("promptTokenCount") or 0)
    # Gemini bills thinking tokens at the output token rate
    out_tok = int(usage.get("candidatesTokenCount") or 0) + int(usage.get("thoughtsTokenCount") or 0)
    cand = (resp.get("candidates") or [{}])[0]
    model_content = cand.get("content") or {"role": "model", "parts": []}
    if "role" not in model_content:
        model_content = {"role": "model", "parts": list(model_content.get("parts") or [])}

    text_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    for idx, part in enumerate(model_content.get("parts") or []):
        if part.get("thought"):
            continue
        if part.get("text"):
            text_parts.append(str(part["text"]))
        elif part.get("functionCall"):
            fc = part["functionCall"]
            args_obj = fc.get("args") or {}
            tool_calls.append({
                "id": fc.get("id") or f"call_{idx}",
                "type": "function",
                "function": {
                    "name": fc.get("name"),
                    "arguments": json.dumps(args_obj, ensure_ascii=False) if isinstance(args_obj, dict) else str(args_obj),
                },
                "_gemini_raw_id": fc.get("id"),
            })
    return "\n".join(text_parts).strip(), tool_calls, model_content, in_tok, out_tok


def _build_openai_batch_line(
    custom_id: str,
    model: str,
    inp: Any,
    tools: list[dict[str, Any]] | None,
    reasoning_effort: str,
    max_tokens: int,
    previous_response_id: str | None = None,
    instructions: str | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "input": inp,
        "max_output_tokens": max_tokens,
    }
    if instructions:
        body["instructions"] = instructions
    if previous_response_id:
        body["previous_response_id"] = previous_response_id
    if reasoning_effort:
        body["reasoning"] = {"effort": reasoning_effort}
    rt = _openai_responses_tools(tools)
    if rt:
        body["tools"] = rt
        body["tool_choice"] = "auto"
    return {
        "custom_id": custom_id,
        "method": "POST",
        "url": "/v1/responses",
        "body": body,
    }


def _build_gemini_batch_line(
    key: str,
    contents: list[dict[str, Any]],
    system_prompt: str,
    tools: list[dict[str, Any]] | None,
    reasoning_effort: str,
    max_tokens: int,
) -> dict[str, Any]:
    gen_cfg: dict[str, Any] = {"maxOutputTokens": max_tokens}
    if reasoning_effort:
        gen_cfg["thinkingConfig"] = {"thinkingLevel": reasoning_effort.upper()}
    req: dict[str, Any] = {
        "contents": contents,
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "generationConfig": gen_cfg,
    }
    gt = _gemini_tools_payload(tools)
    if gt:
        req["tools"] = gt
    return {"key": key, "request": req}


def _http_json(
    url: str,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    data: bytes | None = None,
    timeout: int = 120,
    retries: int = 4,
) -> tuple[dict[str, Any], dict[str, str]]:
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, data=data, method=method, headers=headers or {})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                hdrs = {k.lower(): v for k, v in resp.headers.items()}
                return (json.loads(raw) if raw.strip() else {}), hdrs
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")
            last_err = RuntimeError(f"HTTP {e.code} {method} {url}: {err_body[:500]}")
            if e.code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(min(30.0, 2.5 * (2**attempt)))
                continue
            raise last_err
        except Exception as e:
            last_err = e
            if attempt < retries:
                time.sleep(min(20.0, 2.0 * (2**attempt)))
                continue
            raise
    assert last_err is not None
    raise last_err


def _http_bytes(
    url: str,
    headers: dict[str, str] | None = None,
    timeout: int = 300,
    retries: int = 4,
) -> bytes:
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, method="GET", headers=headers or {})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")
            last_err = RuntimeError(f"HTTP {e.code} GET {url}: {err_body[:500]}")
            if e.code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(min(30.0, 2.5 * (2**attempt)))
                continue
            raise last_err
        except Exception as e:
            last_err = e
            if attempt < retries:
                time.sleep(min(20.0, 2.0 * (2**attempt)))
                continue
            raise
    assert last_err is not None
    raise last_err


def _openai_upload_batch_file(api_key: str, jsonl_bytes: bytes, filename: str) -> str:
    boundary = f"----VeriReadBatch{uuid.uuid4().hex}"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="purpose"\r\n\r\n'
        f"batch\r\n"
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        f"Content-Type: application/jsonl\r\n\r\n"
    ).encode("utf-8") + jsonl_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")
    resp, _ = _http_json(
        "https://api.openai.com/v1/files",
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": f"multipart/form-data; boundary={boundary}",
        },
        data=body,
        timeout=300,
    )
    return str(resp["id"])


def _chunk_jsonl_lines(lines: list[bytes], max_bytes: int) -> list[bytes]:
    chunks: list[bytes] = []
    cur: list[bytes] = []
    cur_len = 0
    for ln in lines:
        if cur and cur_len + len(ln) > max_bytes:
            chunks.append(b"".join(cur))
            cur = [ln]
            cur_len = len(ln)
        else:
            cur.append(ln)
            cur_len += len(ln)
    if cur:
        chunks.append(b"".join(cur))
    return chunks


def _run_openai_batch_turn(
    api_key: str,
    turn_idx: int,
    request_lines: list[dict[str, Any]],
    poll_interval: float,
    max_chunk_mb: int = 150,
    adopt_batches: list[str] | None = None,
    on_submitted: Any = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """Submit (or adopt) OpenAI /v1/responses batch(es) for one turn, poll until complete, return (responses, errors)."""
    auth_hdr = {"Authorization": f"Bearer {api_key}"}

    if adopt_batches:
        batch_ids = list(adopt_batches)
        print(f"  [openai-batch] turn={turn_idx} adopting {len(batch_ids)} in-flight batch(es): {batch_ids}", flush=True)
    else:
        raw_lines = [(json.dumps(r, ensure_ascii=False) + "\n").encode("utf-8") for r in request_lines]
        chunks = _chunk_jsonl_lines(raw_lines, max_chunk_mb * 1024 * 1024)
        batch_ids = []
        for ci, chunk in enumerate(chunks):
            fid = _openai_upload_batch_file(api_key, chunk, f"turn{turn_idx}_chunk{ci}.jsonl")
            b_resp, _ = _http_json(
                "https://api.openai.com/v1/batches",
                method="POST",
                headers={**auth_hdr, "Content-Type": "application/json"},
                data=json.dumps({
                    "input_file_id": fid,
                    "endpoint": "/v1/responses",
                    "completion_window": "24h",
                }).encode("utf-8"),
            )
            bid = str(b_resp["id"])
            batch_ids.append(bid)
            print(
                f"  [openai-batch] turn={turn_idx} chunk={ci+1}/{len(chunks)} "
                f"size={len(chunk)/1e6:.1f}MB batch_id={bid}",
                flush=True,
            )
        if on_submitted is not None:
            on_submitted(batch_ids, [])

    pending = set(batch_ids)
    final_meta: dict[str, dict[str, Any]] = {}
    t0 = time.time()
    while pending:
        for bid in list(pending):
            meta, _ = _http_json(f"https://api.openai.com/v1/batches/{bid}", headers=auth_hdr)
            st = meta.get("status", "unknown")
            counts = meta.get("request_counts") or {}
            if st in ("completed", "failed", "expired", "cancelled"):
                final_meta[bid] = meta
                pending.remove(bid)
                print(
                    f"  [openai-batch] turn={turn_idx} {bid} -> {st} "
                    f"(done={counts.get('completed', 0)}/{counts.get('total', 0)}, "
                    f"failed={counts.get('failed', 0)}, {time.time()-t0:.0f}s)",
                    flush=True,
                )
            else:
                print(
                    f"  [openai-batch] turn={turn_idx} {bid} status={st} "
                    f"({counts.get('completed', 0)}/{counts.get('total', 0)}, {time.time()-t0:.0f}s)",
                    flush=True,
                )
        if pending:
            time.sleep(poll_interval)

    responses: dict[str, dict[str, Any]] = {}
    errors: dict[str, str] = {}
    for bid, meta in final_meta.items():
        if meta.get("output_file_id"):
            raw_out = _http_bytes(
                f"https://api.openai.com/v1/files/{meta['output_file_id']}/content",
                headers=auth_hdr,
            ).decode("utf-8", errors="replace")
            for line in raw_out.splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                cid = str(rec.get("custom_id") or "")
                err = rec.get("error")
                resp_obj = rec.get("response") or {}
                if err:
                    errors[cid] = json.dumps(err)[:400]
                elif int(resp_obj.get("status_code") or 200) >= 400:
                    errors[cid] = f"HTTP {resp_obj.get('status_code')}: {json.dumps(resp_obj.get('body'))[:400]}"
                else:
                    responses[cid] = resp_obj.get("body") or {}
        if meta.get("error_file_id"):
            raw_err = _http_bytes(
                f"https://api.openai.com/v1/files/{meta['error_file_id']}/content",
                headers=auth_hdr,
            ).decode("utf-8", errors="replace")
            for line in raw_err.splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                cid = str(rec.get("custom_id") or "")
                if cid and cid not in responses:
                    errors[cid] = json.dumps(rec.get("error") or rec.get("response"))[:400]
        if meta.get("status") != "completed" and not meta.get("output_file_id"):
            batch_err = json.dumps(meta.get("errors") or meta.get("status"))[:400]
            for r in request_lines:
                cid = str(r["custom_id"])
                if cid not in responses and cid not in errors:
                    errors[cid] = f"OpenAI batch {bid} {meta.get('status')}: {batch_err}"

    return responses, errors


def _gemini_upload_batch_file(api_key: str, jsonl_bytes: bytes, display_name: str) -> str:
    _, hdrs = _http_json(
        "https://generativelanguage.googleapis.com/upload/v1beta/files",
        method="POST",
        headers={
            "x-goog-api-key": api_key,
            "X-Goog-Upload-Protocol": "resumable",
            "X-Goog-Upload-Command": "start",
            "X-Goog-Upload-Header-Content-Length": str(len(jsonl_bytes)),
            "X-Goog-Upload-Header-Content-Type": "application/jsonl",
            "Content-Type": "application/json",
        },
        data=json.dumps({"file": {"display_name": display_name}}).encode("utf-8"),
    )
    upload_url = hdrs.get("x-goog-upload-url")
    if not upload_url:
        raise RuntimeError("Gemini Files API did not return x-goog-upload-url header")
    up_resp, _ = _http_json(
        upload_url,
        method="POST",
        headers={
            "Content-Length": str(len(jsonl_bytes)),
            "X-Goog-Upload-Offset": "0",
            "X-Goog-Upload-Command": "upload, finalize",
        },
        data=jsonl_bytes,
        timeout=300,
    )
    f_obj = up_resp.get("file") or up_resp
    return str(f_obj["name"])


def _gemini_delete_file(api_key: str, file_name: str) -> None:
    """Best-effort delete of a Gemini Files API file to avoid hitting the 20 GiB storage quota."""
    if not file_name:
        return
    try:
        req = urllib.request.Request(
            f"https://generativelanguage.googleapis.com/v1beta/{file_name}",
            method="DELETE",
            headers={"x-goog-api-key": api_key},
        )
        with urllib.request.urlopen(req, timeout=30):
            pass
    except Exception:
        pass


def _run_gemini_batch_turn(
    api_key: str,
    model: str,
    turn_idx: int,
    request_lines: list[dict[str, Any]],
    poll_interval: float,
    max_chunk_mb: int = 1000,
    adopt_batches: list[str] | None = None,
    adopt_files: list[str] | None = None,
    on_submitted: Any = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """Submit (or adopt) Gemini batchGenerateContent job(s) for one turn, poll, clean up files, return (responses, errors)."""
    if adopt_batches:
        batch_names = list(adopt_batches)
        uploaded_files = list(adopt_files or [])
        print(f"  [gemini-batch] turn={turn_idx} adopting {len(batch_names)} in-flight batch(es): {batch_names}", flush=True)
    else:
        raw_lines = [(json.dumps(r, ensure_ascii=False) + "\n").encode("utf-8") for r in request_lines]
        chunks = _chunk_jsonl_lines(raw_lines, max_chunk_mb * 1024 * 1024)
        batch_names = []
        uploaded_files = []
        for ci, chunk in enumerate(chunks):
            file_name = _gemini_upload_batch_file(
                api_key, chunk, f"veriread_t{turn_idx}_c{ci}_{uuid.uuid4().hex[:8]}"
            )
            uploaded_files.append(file_name)
            create_resp, _ = _http_json(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:batchGenerateContent",
                method="POST",
                headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
                data=json.dumps({
                    "batch": {
                        "displayName": f"veriread-{model}-turn{turn_idx}-c{ci}",
                        "inputConfig": {"fileName": file_name},
                    }
                }).encode("utf-8"),
            )
            bname = str(create_resp["name"])
            batch_names.append(bname)
            print(
                f"  [gemini-batch] turn={turn_idx} chunk={ci+1}/{len(chunks)} "
                f"size={len(chunk)/1e6:.1f}MB job={bname}",
                flush=True,
            )
        if on_submitted is not None:
            on_submitted(batch_names, uploaded_files)

    t0 = time.time()
    pending = set(batch_names)
    final_meta: dict[str, dict[str, Any]] = {}
    while pending:
        for bname in list(pending):
            meta, _ = _http_json(
                f"https://generativelanguage.googleapis.com/v1beta/{bname}",
                headers={"x-goog-api-key": api_key},
            )
            state = str(
                meta.get("metadata", {}).get("state")
                or meta.get("state")
                or ("JOB_STATE_SUCCEEDED" if meta.get("done") else "JOB_STATE_RUNNING")
            )
            stats = meta.get("metadata", {}).get("batchStats") or meta.get("batchStats") or {}
            if meta.get("done") or state in (
                "JOB_STATE_SUCCEEDED",
                "JOB_STATE_FAILED",
                "JOB_STATE_CANCELLED",
                "JOB_STATE_EXPIRED",
                "BATCH_STATE_SUCCEEDED",
                "BATCH_STATE_FAILED",
                "BATCH_STATE_CANCELLED",
                "BATCH_STATE_EXPIRED",
            ):
                final_meta[bname] = meta
                pending.remove(bname)
                print(
                    f"  [gemini-batch] turn={turn_idx} {bname} -> {state} "
                    f"(stats={stats}, {time.time()-t0:.0f}s)",
                    flush=True,
                )
            else:
                print(
                    f"  [gemini-batch] turn={turn_idx} {bname} state={state} "
                    f"(stats={stats}, {time.time()-t0:.0f}s)",
                    flush=True,
                )
        if pending:
            time.sleep(poll_interval)

    responses: dict[str, dict[str, Any]] = {}
    errors: dict[str, str] = {}
    resp_files_to_clean: list[str] = []
    for bname, meta in final_meta.items():
        resp_file = (
            meta.get("response", {}).get("responsesFile")
            or meta.get("dest", {}).get("fileName")
            or meta.get("metadata", {}).get("output", {}).get("responsesFile")
        )
        if not resp_file:
            err_msg = json.dumps(meta.get("error") or meta)[:400]
            for r in request_lines:
                k = str(r["key"])
                if k not in responses and k not in errors:
                    errors[k] = f"Gemini batch {bname} failed: {err_msg}"
            continue

        resp_files_to_clean.append(str(resp_file))
        raw_out = _http_bytes(
            f"https://generativelanguage.googleapis.com/download/v1beta/{resp_file}:download?alt=media",
            headers={"x-goog-api-key": api_key},
        ).decode("utf-8", errors="replace")
        for line in raw_out.splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            key = str(rec.get("key") or "")
            if rec.get("status") and not rec.get("response"):
                errors[key] = json.dumps(rec["status"])[:400]
            elif rec.get("error") and not rec.get("response"):
                errors[key] = json.dumps(rec["error"])[:400]
            elif rec.get("response"):
                responses[key] = rec["response"]
            else:
                errors[key] = f"Unexpected Gemini batch line: {line[:300]}"

    # Clean up uploaded batch inputs & downloaded batch outputs to stay under the 20 GiB Files API quota
    for fn in uploaded_files + resp_files_to_clean:
        _gemini_delete_file(api_key, fn)

    return responses, errors


def _finalize_episode_record(
    spec: TaskSpec,
    model: str,
    wire_model: str,
    resolved_provider: str,
    reasoning_effort: str,
    step_res: Any,
    error_str: str,
    prompt_tokens: int,
    completion_tokens: int,
    elapsed: float,
    batch_discount: float = 1.0,
    final_answer: str = "",
    turns: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    info = step_res.info if step_res is not None else {}
    bd = info.get("reward_breakdown") or info.get("breakdown") or {}
    det = bd.get("details") or {}
    in_rate, out_rate = MODEL_PRICING.get(wire_model, MODEL_PRICING.get(model, (0.0, 0.0)))
    cost_usd = batch_discount * (prompt_tokens * in_rate + completion_tokens * out_rate) / 1_000_000.0
    raw_total = float(step_res.reward) if step_res is not None else 0.0
    return {
        "task_id": spec.task_id,
        "code": spec.code,
        "task_type": spec.task_type,
        "output_format": spec.output_format,
        "model": model,
        "provider": resolved_provider,
        "reasoning_effort": reasoning_effort,
        "batch_mode": batch_discount < 1.0,
        "error": error_str or None,
        "reward_total": raw_total,
        "reward_base_total": float(bd.get("base_total", raw_total)),
        "reward_format": float(bd.get("format_reward", 0.0)),
        "reward_text": float(bd.get("text_reward", 0.0)),
        "reward_geometry": float(bd.get("geometry_reward", 0.0)),
        "reward_vqa": float(bd.get("vqa_reward", 0.0)),
        "reward_tool_bonus": float(bd.get("tool_bonus", 0.0)),
        "turns_used": int(info.get("turns_used", 0)),
        "tool_calls_used": int(info.get("tool_calls_used", 0)),
        "grounded_tool_hits": int(det.get("grounded_hits", det.get("grounded_tool_hits", info.get("grounded_tool_hits", 0)))),
        "repetition_loop": bool(det.get("repetition_loop", info.get("repetition_loop", False))),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cost_usd": round(cost_usd, 6),
        "elapsed_s": round(elapsed, 2),
        "final_answer": final_answer,
        "turns": turns or [],
    }


def _compress_data_url_for_batch(data_url: str, max_side: int = 1280, quality: int = 82) -> str:
    """Re-encode large PNG/high-res tool crops into compact JPEG data URLs to shrink batch uploads ~4-5x."""
    if not data_url or "," not in data_url:
        return data_url
    try:
        import base64
        import io
        from PIL import Image

        header, b64 = data_url.split(",", 1)
        raw = base64.b64decode(b64)
        # Skip if already a compact JPEG under 200 KB
        if "image/jpeg" in header and len(raw) < 200_000:
            return data_url
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        w, h = im.size
        if max(w, h) > max_side:
            scale = max_side / max(w, h)
            im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=quality, optimize=True)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return data_url


def _estimate_batch_spend_usd(
    model: str,
    wire_model: str,
    completed: list[dict[str, Any]],
    active: dict[str, dict[str, Any]],
    batch_discount: float = 0.5,
) -> float:
    """Compute true cumulative batch spend (finished + in-flight episodes) in USD."""
    in_r, out_r = MODEL_PRICING.get(model, MODEL_PRICING.get(wire_model, (0.0, 0.0)))
    spent = sum(float(r.get("cost_usd", 0.0)) for r in completed)
    for st in active.values():
        spent += (
            (st.get("prompt_tokens", 0) * in_r + st.get("completion_tokens", 0) * out_r) / 1e6
        ) * batch_discount
    return spent


def run_batch_episodes(
    specs: list[TaskSpec],
    model: str,
    provider: str,
    reasoning_effort: str,
    max_turns: int,
    max_tokens: int,
    enable_tools: bool,
    out_path: Path,
    poll_interval: float = 15.0,
    max_tool_calls: int = 8,
    max_budget_usd: float = 0.0,
) -> list[dict[str, Any]]:
    """Run turn-by-turn synchronized Batch API evaluation (50% off) for OpenAI or Gemini.

    Crash-safe & cost-guarded:
      - Persists `batch_checkpoint.json` (in-flight batch IDs, turn_idx, cumulative tokens, actions, traces)
        so restarts adopt running batches and resume mid-episode with zero duplicate spend.
      - Caps per-episode tool calls (`max_tool_calls`, default 8) to prevent penalized 20-call blowups.
      - Enforces optional hard `--max-budget-usd` circuit breaker before submitting each turn.
    """
    import inspect

    _, api_key, wire_model, resolved_provider = _resolve_endpoint(model, provider)
    if resolved_provider not in ("openai", "gemini"):
        raise ValueError(
            f"--batch only supports direct OpenAI or Gemini models (resolved provider={resolved_provider!r} for {model!r})."
        )

    t0 = time.time()
    slug = model.replace("/", "_").replace(":", "_")
    state_dir = out_path.parent / f".batch_state_{slug}"
    state_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = state_dir / "batch_checkpoint.json"
    spec_by_id = {sp.task_id: sp for sp in specs}

    # Load already-finished episode IDs so resumed runs never duplicate completed rows
    done_ids: set[str] = set()
    prior_completed: list[dict[str, Any]] = []
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if not rec.get("error"):
                    done_ids.add(rec["task_id"])
                    prior_completed.append(rec)

    def _save_checkpoint(
        turn_idx: int,
        active_map: dict[str, dict[str, Any]],
        pending_batches: list[str] | None = None,
        uploaded_files: list[str] | None = None,
    ) -> None:
        payload = {
            "model": model,
            "turn_idx": turn_idx,
            "pending_batches": list(pending_batches or []),
            "uploaded_files": list(uploaded_files or []),
            "active": {
                tid: {
                    "payload_file": st["payload_file"].name,
                    "system_prompt": st["system_prompt"],
                    "past_actions": st["past_actions"],
                    "turn_traces": st["turn_traces"],
                    "prompt_tokens": int(st["prompt_tokens"]),
                    "completion_tokens": int(st["completion_tokens"]),
                    "tool_calls_used": int(st.get("tool_calls_used", 0)),
                    "prev_response_id": st.get("prev_response_id"),
                }
                for tid, st in active_map.items()
            },
        }
        tmp = ckpt_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp.replace(ckpt_path)

    active: dict[str, dict[str, Any]] = {}
    start_turn = 0
    adopt_batches: list[str] = []
    adopt_files: list[str] = []

    if ckpt_path.exists():
        try:
            ck = json.loads(ckpt_path.read_text(encoding="utf-8"))
            start_turn = int(ck.get("turn_idx", 0))
            adopt_batches = list(ck.get("pending_batches") or [])
            adopt_files = list(ck.get("uploaded_files") or [])
            for tid, meta in (ck.get("active") or {}).items():
                if tid in done_ids or tid not in spec_by_id:
                    continue
                pf = state_dir / str(meta["payload_file"])
                if not pf.exists():
                    continue
                active[tid] = {
                    "spec": spec_by_id[tid],
                    "system_prompt": meta["system_prompt"],
                    "payload_file": pf,
                    "past_actions": list(meta.get("past_actions") or []),
                    "turn_traces": list(meta.get("turn_traces") or []),
                    "prompt_tokens": int(meta.get("prompt_tokens", 0)),
                    "completion_tokens": int(meta.get("completion_tokens", 0)),
                    "tool_calls_used": int(meta.get("tool_calls_used", 0)),
                    "prev_response_id": meta.get("prev_response_id"),
                }
            if active:
                print(
                    f"  [{model} batch] Resumed checkpoint at turn={start_turn} "
                    f"({len(active)} active episodes, {len(adopt_batches)} in-flight batch(es))",
                    flush=True,
                )
        except Exception as exc:
            print(f"  [{model} batch] Warning: could not load checkpoint ({exc}); starting fresh.", flush=True)
            active = {}
            start_turn = 0
            adopt_batches = []
            adopt_files = []

    if not active:
        pending_specs = [sp for sp in specs if sp.task_id not in done_ids]
        for idx, sp in enumerate(pending_specs):
            env = MultiTurnOCREnv(
                dataset=OCRDataset([]),
                max_turns=max_turns,
                enable_tools=enable_tools,
                max_image_side=1600,
                max_tool_calls=max_tool_calls if max_tool_calls > 0 else None,
            )
            obs = env.reset(task_spec=sp)
            payload_file = state_dir / f"{idx:04d}.json"
            if resolved_provider == "openai":
                init_payload: Any = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": obs.user_prompt},
                            {"type": "input_image", "image_url": obs.image_data_url},
                        ],
                    }
                ]
            else:
                parts: list[dict[str, Any]] = [{"text": obs.user_prompt}]
                if obs.image_data_url:
                    img_u = _compress_data_url_for_batch(obs.image_data_url, max_side=1600, quality=85)
                    parts.append({"inlineData": _data_url_to_inline_data(img_u)})
                init_payload = [{"role": "user", "parts": parts}]
            payload_file.write_text(json.dumps(init_payload, ensure_ascii=False), encoding="utf-8")
            active[sp.task_id] = {
                "spec": sp,
                "system_prompt": obs.system_prompt,
                "payload_file": payload_file,
                "past_actions": [],
                "turn_traces": [],
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "tool_calls_used": 0,
                "prev_response_id": None,
            }
            del env, obs, init_payload
            if (idx + 1) % 50 == 0 or (idx + 1) == len(pending_specs):
                print(
                    f"  [{model} batch] Prepared {idx+1}/{len(pending_specs)} initial prompts ({time.time()-t0:.1f}s)",
                    flush=True,
                )
        if active:
            _save_checkpoint(0, active)

    completed_records: list[dict[str, Any]] = []
    with out_path.open("a", encoding="utf-8") as fout:
        for turn_idx in range(start_turn, max_turns):
            if not active:
                break

            # Hard budget circuit breaker (only before submitting a NEW turn; always finish adopting an already-paid batch)
            est_spent = _estimate_batch_spend_usd(model, wire_model, prior_completed + completed_records, active)
            if max_budget_usd > 0.0 and est_spent >= max_budget_usd and not adopt_batches:
                _save_checkpoint(turn_idx, active)
                print(
                    f"  [{model} batch] [BUDGET STOP] Cumulative spend ${est_spent:.2f} >= --max-budget-usd ${max_budget_usd:.2f}. "
                    f"Saved checkpoint at turn {turn_idx} ({len(active)} active episodes). Stopping cleanly.",
                    flush=True,
                )
                break

            print(
                f"  [{model} batch] Turn {turn_idx}/{max_turns-1}: "
                f"{'adopting' if adopt_batches else 'submitting'} {len(active)} active episodes "
                f"(cum_spend=${est_spent:.2f})...",
                flush=True,
            )

            def _on_sub(bids: list[str], ufiles: list[str]) -> None:
                _save_checkpoint(turn_idx, active, pending_batches=bids, uploaded_files=ufiles)

            if resolved_provider == "openai":
                req_lines = [
                    _build_openai_batch_line(
                        custom_id=tid,
                        model=wire_model,
                        inp=json.loads(st["payload_file"].read_text(encoding="utf-8")),
                        tools=(
                            TOOL_SCHEMAS
                            if (enable_tools and turn_idx < max_turns - 1 and st.get("tool_calls_used", 0) < max_tool_calls)
                            else None
                        ),
                        reasoning_effort=reasoning_effort,
                        max_tokens=max_tokens,
                        previous_response_id=st["prev_response_id"],
                        instructions=st["system_prompt"] if st["prev_response_id"] is None else None,
                    )
                    for tid, st in active.items()
                ]
                sig = inspect.signature(_run_openai_batch_turn)
                kw: dict[str, Any] = {"poll_interval": poll_interval}
                if "adopt_batches" in sig.parameters:
                    kw["adopt_batches"] = adopt_batches or None
                if "on_submitted" in sig.parameters:
                    kw["on_submitted"] = _on_sub
                resps, errs = _run_openai_batch_turn(api_key, turn_idx, req_lines, **kw)
                del req_lines
            else:
                req_lines = [
                    _build_gemini_batch_line(
                        key=tid,
                        contents=json.loads(st["payload_file"].read_text(encoding="utf-8")),
                        system_prompt=st["system_prompt"],
                        tools=(
                            TOOL_SCHEMAS
                            if (enable_tools and turn_idx < max_turns - 1 and st.get("tool_calls_used", 0) < max_tool_calls)
                            else None
                        ),
                        reasoning_effort=reasoning_effort,
                        max_tokens=max_tokens,
                    )
                    for tid, st in active.items()
                ]
                sig = inspect.signature(_run_gemini_batch_turn)
                kw = {"poll_interval": poll_interval}
                if "adopt_batches" in sig.parameters:
                    kw["adopt_batches"] = adopt_batches or None
                if "adopt_files" in sig.parameters:
                    kw["adopt_files"] = adopt_files or None
                if "on_submitted" in sig.parameters:
                    kw["on_submitted"] = _on_sub
                resps, errs = _run_gemini_batch_turn(api_key, wire_model, turn_idx, req_lines, **kw)
                del req_lines

            adopt_batches = []
            adopt_files = []

            next_active: dict[str, dict[str, Any]] = {}
            finished_this_turn = 0
            for tid, st in active.items():
                sp = st["spec"]
                if tid in errs or tid not in resps:
                    rec = _finalize_episode_record(
                        spec=sp,
                        model=model,
                        wire_model=wire_model,
                        resolved_provider=resolved_provider,
                        reasoning_effort=reasoning_effort,
                        step_res=None,
                        error_str=errs.get(tid, "Missing batch response"),
                        prompt_tokens=st["prompt_tokens"],
                        completion_tokens=st["completion_tokens"],
                        elapsed=time.time() - t0,
                        batch_discount=0.5,
                        turns=st["turn_traces"],
                    )
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    completed_records.append(rec)
                    finished_this_turn += 1
                    continue

                resp = resps[tid]
                model_content: dict[str, Any] | None = None
                content = ""
                tool_calls: list[dict[str, Any]] = []
                try:
                    if resolved_provider == "openai":
                        st["prev_response_id"] = resp.get("id")
                        content, tool_calls, in_t, out_t = _parse_openai_responses_output(resp)
                    else:
                        content, tool_calls, model_content, in_t, out_t = _parse_gemini_generate_content_output(resp)

                    st["prompt_tokens"] += in_t
                    st["completion_tokens"] += out_t
                    action: str | dict[str, Any] = {"content": content, "tool_calls": tool_calls} if tool_calls else content

                    # Reconstruct env on demand and replay prior tool turns so zero PIL images stay in RAM
                    env = MultiTurnOCREnv(
                        dataset=OCRDataset([]),
                        max_turns=max_turns,
                        enable_tools=enable_tools,
                        max_image_side=1600,
                        max_tool_calls=max_tool_calls if max_tool_calls > 0 else None,
                    )
                    env.reset(task_spec=sp)
                    for prev_act in st["past_actions"]:
                        env.step(prev_act)
                    step_res = env.step(action)
                    st["past_actions"].append(action)
                    st["tool_calls_used"] = int(step_res.info.get("tool_calls_used", st.get("tool_calls_used", 0)))
                    fb_compact = [
                        {"name": fb.get("name"), "ok": fb.get("ok"), "message": fb.get("message")}
                        for fb in (step_res.observation.tool_feedback if step_res.observation else [])
                    ]
                    st["turn_traces"].append({
                        "turn": turn_idx + 1,
                        "content": content,
                        "tool_calls": [
                            {"name": tc["function"]["name"], "arguments": tc["function"]["arguments"]}
                            for tc in tool_calls
                        ],
                        "tool_feedback": fb_compact,
                    })
                    del env
                except Exception as exc:
                    rec = _finalize_episode_record(
                        spec=sp,
                        model=model,
                        wire_model=wire_model,
                        resolved_provider=resolved_provider,
                        reasoning_effort=reasoning_effort,
                        step_res=None,
                        error_str=str(exc),
                        prompt_tokens=st["prompt_tokens"],
                        completion_tokens=st["completion_tokens"],
                        elapsed=time.time() - t0,
                        batch_discount=0.5,
                        turns=st["turn_traces"],
                    )
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    completed_records.append(rec)
                    finished_this_turn += 1
                    continue

                if step_res.terminated or step_res.truncated or step_res.observation is None:
                    rec = _finalize_episode_record(
                        spec=sp,
                        model=model,
                        wire_model=wire_model,
                        resolved_provider=resolved_provider,
                        reasoning_effort=reasoning_effort,
                        step_res=step_res,
                        error_str="",
                        prompt_tokens=st["prompt_tokens"],
                        completion_tokens=st["completion_tokens"],
                        elapsed=time.time() - t0,
                        batch_discount=0.5,
                        final_answer=content,
                        turns=st["turn_traces"],
                    )
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    completed_records.append(rec)
                    finished_this_turn += 1
                    try:
                        st["payload_file"].unlink(missing_ok=True)
                    except Exception:
                        pass
                    continue

                next_obs = step_res.observation
                if resolved_provider == "openai":
                    next_items: list[dict[str, Any]] = []
                    if tool_calls:
                        fb_by_id = {fb.get("call_id"): fb for fb in next_obs.tool_feedback if fb.get("call_id")}
                        for tc in tool_calls:
                            tc_id = tc["id"]
                            fb = fb_by_id.get(tc_id)
                            fb_msg = fb["message"] if fb else "Skipped (max tool calls reached)."
                            next_items.append({
                                "type": "function_call_output",
                                "call_id": tc_id,
                                "output": fb_msg,
                            })
                        img_parts = [
                            {"type": "input_image", "image_url": _compress_data_url_for_batch(fb["image_data_url"])}
                            for fb in next_obs.tool_feedback
                            if fb.get("image_data_url")
                        ]
                        next_items.append({
                            "role": "user",
                            "content": [{"type": "input_text", "text": next_obs.user_prompt}] + img_parts,
                        })
                    else:
                        fb_texts = [f"[{fb['name']}] {fb['message']}" for fb in next_obs.tool_feedback]
                        ucontent: list[dict[str, Any]] = [
                            {"type": "input_text", "text": "\n".join(fb_texts) + "\n\n" + next_obs.user_prompt}
                        ]
                        for fb in next_obs.tool_feedback:
                            if fb.get("image_data_url"):
                                ucontent.append({"type": "input_image", "image_url": _compress_data_url_for_batch(fb["image_data_url"])})
                        next_items.append({"role": "user", "content": ucontent})
                    st["payload_file"].write_text(json.dumps(next_items, ensure_ascii=False), encoding="utf-8")
                else:
                    contents = json.loads(st["payload_file"].read_text(encoding="utf-8"))
                    if model_content is not None:
                        contents.append(model_content)
                    user_parts: list[dict[str, Any]] = []
                    if tool_calls:
                        fb_by_id = {fb.get("call_id"): fb for fb in next_obs.tool_feedback if fb.get("call_id")}
                        for tc in tool_calls:
                            tc_id = tc["id"]
                            fb = fb_by_id.get(tc_id)
                            fb_msg = fb["message"] if fb else "Skipped (max tool calls reached)."
                            fr: dict[str, Any] = {
                                "name": tc["function"]["name"],
                                "response": {"output": fb_msg},
                            }
                            if tc.get("_gemini_raw_id"):
                                fr["id"] = tc["_gemini_raw_id"]
                            user_parts.append({"functionResponse": fr})
                        for fb in next_obs.tool_feedback:
                            if fb.get("image_data_url"):
                                comp_u = _compress_data_url_for_batch(fb["image_data_url"], max_side=1280, quality=82)
                                user_parts.append({"inlineData": _data_url_to_inline_data(comp_u)})
                        user_parts.append({"text": next_obs.user_prompt})
                    else:
                        fb_texts = [f"[{fb['name']}] {fb['message']}" for fb in next_obs.tool_feedback]
                        user_parts.append({"text": "\n".join(fb_texts) + "\n\n" + next_obs.user_prompt})
                        for fb in next_obs.tool_feedback:
                            if fb.get("image_data_url"):
                                comp_u = _compress_data_url_for_batch(fb["image_data_url"], max_side=1280, quality=82)
                                user_parts.append({"inlineData": _data_url_to_inline_data(comp_u)})
                    contents.append({"role": "user", "parts": user_parts})
                    st["payload_file"].write_text(json.dumps(contents, ensure_ascii=False), encoding="utf-8")
                next_active[tid] = st

            active = next_active
            if active:
                _save_checkpoint(turn_idx + 1, active)
            else:
                ckpt_path.unlink(missing_ok=True)

            cum_spent = _estimate_batch_spend_usd(model, wire_model, prior_completed + completed_records, active)
            s = summarize_results(completed_records) if completed_records else {"reward_total": 0.0, "n_err": 0, "cost_usd": 0.0}
            print(
                f"  [{model} batch] After turn {turn_idx}: +{finished_this_turn} finished "
                f"({len(prior_completed) + len(completed_records)}/{len(specs)} done, {len(active)} continuing) "
                f"total={s['reward_total']:.4f} err={s['n_err']} cum_spend=${cum_spent:.2f}",
                flush=True,
            )

    if not active:
        ckpt_path.unlink(missing_ok=True)
    return completed_records


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--image-root-replace", default="", help="Replace /data/ocr-rl-data with this local path")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--provider", default="auto", choices=["auto", "openrouter"])
    ap.add_argument("--reasoning-effort", default="xhigh")
    ap.add_argument("--max-turns", type=int, default=5)
    ap.add_argument("--max-tool-calls", type=int, default=8, help="Hard cap on tool calls per episode (matches RewardEngine penalty threshold)")
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--no-tools", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--batch", action="store_true", help="Use turn-by-turn 50%-off Batch API (OpenAI & Gemini direct)")
    ap.add_argument("--batch-poll-interval", type=float, default=15.0, help="Seconds between Batch API status polls")
    ap.add_argument("--max-budget-usd", type=float, default=0.0, help="Hard USD budget stop before submitting next batch turn (0 = unlimited)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    specs = load_eval_manifest(args.manifest)
    if args.image_root_replace:
        for sp in specs:
            sp.image_path = sp.image_path.replace("/data/ocr-rl-data", args.image_root_replace.rstrip("/"))
    if args.limit > 0:
        specs = specs[: args.limit]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    summary_all: dict[str, Any] = (
        json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    )
    summary_lock = threading.Lock()

    def _run_one_model(model: str) -> None:
        slug = model.replace("/", "_").replace(":", "_")
        out_path = out_dir / f"{slug}.jsonl"
        existing: dict[str, dict[str, Any]] = {}
        if out_path.exists():
            for line in out_path.read_text().splitlines():
                if line.strip():
                    rec = json.loads(line)
                    if not rec.get("error"):
                        existing[rec["task_id"]] = rec
        todo = [sp for sp in specs if sp.task_id not in existing]
        mode_tag = "BATCH (50% off)" if args.batch else f"sync workers={args.workers}"
        print(
            f"\n=== Evaluating {model} (provider={args.provider}, effort={args.reasoning_effort}, "
            f"mode={mode_tag}, max_turns={args.max_turns}, todo={len(todo)}/{len(specs)}) ===",
            flush=True,
        )

        lock = threading.Lock()
        done_rows = list(existing.values())
        t0 = time.time()

        if todo:
            if args.batch:
                batch_rows = run_batch_episodes(
                    specs=todo,
                    model=model,
                    provider=args.provider,
                    reasoning_effort=args.reasoning_effort,
                    max_turns=args.max_turns,
                    max_tokens=args.max_tokens,
                    enable_tools=not args.no_tools,
                    out_path=out_path,
                    poll_interval=args.batch_poll_interval,
                    max_tool_calls=args.max_tool_calls,
                    max_budget_usd=args.max_budget_usd,
                )
                done_rows.extend(batch_rows)
            else:
                with out_path.open("a", encoding="utf-8") as fout:
                    with ThreadPoolExecutor(max_workers=args.workers) as ex:
                        futs = {
                            ex.submit(
                                run_single_episode,
                                sp,
                                model,
                                args.provider,
                                args.reasoning_effort,
                                args.max_turns,
                                args.max_tokens,
                                not args.no_tools,
                                args.max_tool_calls,
                            ): sp
                            for sp in todo
                        }
                        completed = 0
                        for fut in as_completed(futs):
                            rec = fut.result()
                            with lock:
                                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                                fout.flush()
                                done_rows.append(rec)
                                completed += 1
                                if completed % 10 == 0 or completed == len(todo):
                                    s = summarize_results(done_rows)
                                    print(
                                        f"  [{model}] {len(done_rows)}/{len(specs)} ({time.time()-t0:.0f}s) "
                                        f"total={s['reward_total']:.4f} fmt={s['reward_format']:.3f} "
                                        f"text={s['reward_text']:.3f} geom={s['reward_geometry']:.3f} "
                                        f"vqa={s['reward_vqa']:.3f} tool={s['reward_tool_bonus']:.4f} "
                                        f"err={s['n_err']} cost=${s['cost_usd']:.2f}",
                                        flush=True,
                                    )

        summary = summarize_results(done_rows)
        with summary_lock:
            summary_all[model] = summary
            summary_path.write_text(json.dumps(summary_all, indent=2), encoding="utf-8")
        print(f"FINISHED {model}: {json.dumps({k: v for k, v in summary.items() if k not in ('by_task', 'by_format')})}", flush=True)

    if args.batch and len(args.models) > 1:
        with ThreadPoolExecutor(max_workers=len(args.models)) as ex:
            futs = [ex.submit(_run_one_model, m) for m in args.models]
            for fut in as_completed(futs):
                fut.result()
    else:
        for m in args.models:
            _run_one_model(m)


if __name__ == "__main__":
    main()
