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

# Dec 2026 standard rates ($ per 1M input / output tokens)
MODEL_PRICING: dict[str, tuple[float, float]] = {
    "gemini-4-neon": (3.00, 15.00),
    "gemini-4-hydrogen": (1.50, 7.50),
    "gemini-3.8-flash": (0.75, 3.75),
    "gpt-6.2-sol": (2.00, 10.00),
    "gpt-6.1-terra": (1.00, 5.00),
    "openai/gpt-6.2-sol": (2.00, 10.00),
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
            os.environ["GEMINI_API_KEY"],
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
) -> dict[str, Any]:
    url, api_key, wire_model, resolved_provider = _resolve_endpoint(model, provider)
    env = MultiTurnOCREnv(
        dataset=OCRDataset([]),
        max_turns=max_turns,
        enable_tools=enable_tools,
        max_image_side=1600,
    )
    obs = env.reset(task_spec=spec)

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
                use_tools = TOOL_SCHEMAS if (enable_tools and turn_idx < max_turns - 1) else None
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
                next_items: list[dict[str, Any]] = []
                if tool_calls:
                    fb_by_id = {fb.get("call_id"): fb for fb in next_obs.tool_feedback if fb.get("call_id")}
                    for tc in tool_calls:
                        tc_id = tc["id"]
                        fb = fb_by_id.get(tc_id)
                        fb_msg = fb["message"] if fb else "Skipped (max 3 tool calls per turn)."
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
                use_tools = TOOL_SCHEMAS if (enable_tools and turn_idx < max_turns - 1) else None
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
                img_parts_chat: list[dict[str, Any]] = []
                if tool_calls:
                    fb_by_id = {fb.get("call_id"): fb for fb in next_obs.tool_feedback if fb.get("call_id")}
                    for tc in tool_calls:
                        tc_id = tc.get("id") or "call_0"
                        fb = fb_by_id.get(tc_id)
                        fb_msg = fb["message"] if fb else "Skipped (max 3 tool calls per turn)."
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

    return {
        "task_id": spec.task_id,
        "code": spec.code,
        "task_type": spec.task_type,
        "output_format": spec.output_format,
        "model": model,
        "provider": resolved_provider,
        "reasoning_effort": reasoning_effort,
        "error": error_str or None,
        "reward_total": float(step_res.reward) if step_res is not None else 0.0,
        "reward_format": float(bd.get("format_reward", 0.0)),
        "reward_text": float(bd.get("text_reward", 0.0)),
        "reward_geometry": float(bd.get("geometry_reward", 0.0)),
        "reward_vqa": float(bd.get("vqa_reward", 0.0)),
        "reward_tool_bonus": float(bd.get("tool_bonus", 0.0)),
        "turns_used": int(info.get("turns_used", 0)),
        "tool_calls_used": int(info.get("tool_calls_used", 0)),
        "grounded_tool_hits": int(det.get("grounded_tool_hits", info.get("grounded_tool_hits", 0))),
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--image-root-replace", default="", help="Replace /data/ocr-rl-data with this local path")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--provider", default="auto", choices=["auto", "openrouter"])
    ap.add_argument("--reasoning-effort", default="xhigh")
    ap.add_argument("--max-turns", type=int, default=5)
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--no-tools", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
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
    summary_all: dict[str, Any] = {}

    for model in args.models:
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
        print(f"\n=== Evaluating {model} (provider={args.provider}, effort={args.reasoning_effort}, todo={len(todo)}/{len(specs)}) ===", flush=True)

        lock = threading.Lock()
        done_rows = list(existing.values())
        t0 = time.time()

        if todo:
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
        summary_all[model] = summary
        (out_dir / "summary.json").write_text(json.dumps(summary_all, indent=2), encoding="utf-8")
        print(f"FINISHED {model}: {json.dumps({k: v for k, v in summary.items() if k not in ('by_task', 'by_format')})}", flush=True)


if __name__ == "__main__":
    main()
