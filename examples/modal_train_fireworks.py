"""
Modal CPU launcher for training VLMs (Inkling 2 Small) on VeriRead via Fireworks Serverless Training.

Architecture:
  - Modal runs a cheap CPU-only container (no GPU needed) with two persistent Volumes:
      * `ocr-rl-data` mounted at `/data` (cached dataset images + GT + eval_manifest_305.jsonl)
      * `ocr-rl-runs` mounted at `/runs` (Fireworks RL logs, metrics.jsonl, eval transcripts)
  - Fireworks' shared serverless GPUs execute all rollout sampling, LoRA forward/backward, and optim_step.

Setup:
    modal secret create --force ocr-rl-fireworks-secret FIREWORKS_API_KEY="$FIREWORKS_API_KEY"

Usage:
    # 1. Quick 1-step end-to-end multimodal RL smoke test on Inkling 2 Small (free tier)
    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run examples/modal_train_fireworks.py --mode smoke

    # 2. Full detached RL training run (up to 24h per job)
    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run --detach examples/modal_train_fireworks.py \
        --mode train --run-name veriread-inkling2-small-fw-free
"""
from __future__ import annotations

import functools
import json
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

import modal

APP_NAME = "veriread-fireworks-rl"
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
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install(
        "torch>=2.10.0",
        extra_index_url="https://download.pytorch.org/whl/cpu",
    )
    .pip_install(
        "fireworks-ai[training]>=1.2.43",
        "transformers>=4.45.0",
        "datasets>=2.20.0",
        "pyarrow>=16.0.0",
        "huggingface_hub>=0.24.0",
        "hf_transfer>=0.1.8",
        "pydantic>=2.6.0",
        "pillow>=10.0.0",
        "numpy",
    )
    .run_commands(
        "git clone --depth 1 https://github.com/fw-ai-external/cookbook.git /opt/fw_cookbook",
    )
    .env({
        "PYTHONPATH": "/opt/veriread:/opt/fw_cookbook",
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
        "HF_HOME": "/tmp/hf_cache",
    })
    .add_local_dir(str(_LOCAL_PKG_DIR), remote_path="/opt/veriread")
)

secrets = [
    modal.Secret.from_name(FW_SECRET_NAME),
    modal.Secret.from_name(TINKER_SECRET_NAME),
]


def _is_free_tier_busy(exc: BaseException) -> bool:
    """True for Fireworks' "one free-tier run at a time" error (e.g. after a Modal preemption restart)."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if type(exc).__name__ == "FreeTierError" or "free tier runs one training run" in str(exc):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def _run_with_free_tier_retry(fn, *, max_wait_s: float = 3 * 3600, sleep_s: float = 180.0):
    """Retry ``fn`` while the previous (orphaned) free-tier run is still registered; re-raise anything else."""
    deadline = time.time() + max_wait_s
    attempt = 0
    while True:
        try:
            return fn()
        except BaseException as exc:  # noqa: BLE001
            if not _is_free_tier_busy(exc) or time.time() + sleep_s > deadline:
                raise
            attempt += 1
            print(
                f"[fw-rl] FreeTierError (previous run still active); retry #{attempt} in {sleep_s:.0f}s",
                flush=True,
            )
            time.sleep(sleep_s)


def _delete_fw_session(api_key: str, session_name: str | None) -> None:
    if not session_name:
        return
    # session_name may be either "accounts/<acct>/trainingSessions/ts-..." or bare "ts-..."
    if not session_name.startswith("accounts/"):
        return
    url = f"https://api.fireworks.ai/v1/{session_name}"
    req = urllib.request.Request(
        url,
        method="DELETE",
        headers={"Authorization": f"Bearer {api_key}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            print(f"[cleanup] DELETE {session_name} -> HTTP {resp.status}", flush=True)
    except Exception as exc:
        print(f"[cleanup] DELETE {session_name} failed: {exc}", flush=True)


@app.function(
    image=image,
    cpu=8.0,
    memory=16384,
    timeout=86400,
    volumes={"/data": data_vol, "/runs": runs_vol},
    secrets=secrets,
)
def train_fireworks_rl(
    run_name: str = "veriread-inkling2-small-fw-free",
    base_model: str = "accounts/fireworks/models/inkling-2-small",
    dataset_root: str = "/data/ocr-rl-data",
    tokenizer_model: str = "thinkingmachines/Inkling-2-Small",
    renderer_name: str = "inkling2",
    training_tier: str = "free",
    num_train_rows: int = 8000,
    prompt_groups_per_step: int = 8,
    completions_per_prompt: int = 4,
    min_group_size: int = 2,
    max_concurrency_rollout_sample: int = 16,
    max_completion_tokens: int = 10240,
    eval_max_completion_tokens: int = 16384,
    max_seq_len: int = 65536,
    temperature: float = 1.0,
    lora_rank: int = 32,
    lora_alpha: int = 32,
    learning_rate: float = 5e-5,
    dcp_save_interval: int = 10,
    evaluation_interval: int = 25,
    eval_max_rows: int = 305,
    eval_concurrency: int = 16,
    max_turns: int = 5,
    max_tool_calls: int = 4,
    single_turn_prob: float = 0.30,
    max_image_side: int = 1600,
    shape_reward: bool = False,
    reward_scale: float = 2.0,
    tight_grounding_weight: float = 0.55,
    grounding_boost: float = 1.5,
    seed: int = 42,
    init_from_checkpoint: str = "",
    step_offset: int = 0,
    cleanup_session: bool = True,
    eval_manifest: str = "/data/eval_manifest_305.jsonl",
    quality_flags: str = "/data/quality_flags.jsonl",
) -> dict[str, Any]:
    """Run VeriRead GRPO RL training on Fireworks Serverless Training."""
    for p in ("/opt/veriread", "/opt/fw_cookbook"):
        if p not in sys.path:
            sys.path.insert(0, p)

    from training.recipes.experiment import async_rl_loop_serverless
    from training.recipes.experiment.async_rl_loop_serverless import Config
    from training.utils.rl.losses import has_reward_variance

    from veriread import OCRDataset
    from veriread.adapters.fireworks_adapter import (
        AdaptiveTaskSampler,
        FireworksVeriReadConfig,
        build_veriread_eval_rows,
        build_veriread_train_slots,
        make_veriread_evaluation_fn,
        make_veriread_rollout_fn,
    )
    from veriread.rl_hygiene import build_grounding_task_boosts

    api_key = os.environ["FIREWORKS_API_KEY"]
    log_dir = Path(f"/runs/{run_name}")
    log_dir.mkdir(parents=True, exist_ok=True)

    root_str = dataset_root or "/data/ocr-rl-data"
    data_root = Path(root_str)
    is_local_mirror = (data_root / "data").is_dir()
    is_manifest_file = root_str.endswith(".jsonl") and data_root.is_file()
    qf = quality_flags if quality_flags and Path(quality_flags).exists() else None
    em: str | None = eval_manifest if eval_manifest and Path(eval_manifest).exists() else None
    if em is None and not is_local_mirror and not is_manifest_file and "/" in root_str:
        try:
            from huggingface_hub import hf_hub_download

            em = hf_hub_download(
                repo_id=root_str,
                repo_type="dataset",
                filename="eval_manifest_305.jsonl",
                token=os.environ.get("HF_TOKEN"),
            )
        except Exception:
            em = None

    t0 = time.time()
    all_eval_rows = build_veriread_eval_rows(em) if em else []
    exclude_ids = {r["task"].sample_id for r in all_eval_rows} if all_eval_rows else None
    eval_rows = all_eval_rows[:eval_max_rows] if (eval_max_rows and eval_max_rows > 0) else all_eval_rows

    print(
        f"[fw-rl] Loading dataset from {root_str} "
        f"(quality_flags={qf}, exclude={len(exclude_ids or ())} test IDs)...",
        flush=True,
    )
    if is_manifest_file:
        ds = OCRDataset.from_manifest_jsonl(data_root, split="train")
        if len(ds) == 0:
            ds = OCRDataset.from_manifest_jsonl(data_root)
    elif is_local_mirror:
        ds = OCRDataset.from_hf_local_mirror(
            data_root,
            quality_flags_path=qf,
            gold_only=bool(qf),
            exclude_sample_ids=exclude_ids,
        )
    else:
        ds = OCRDataset.from_hf_dataset(root_str, split="train")
    print(f"[fw-rl] Loaded {len(ds)} train samples in {time.time() - t0:.1f}s", flush=True)

    if eval_rows and any(not Path(r["task"].image_path).exists() for r in eval_rows):
        test_lookup = {s.sample_id: str(s.image_path) for s in ds.samples}
        if not is_local_mirror and not is_manifest_file:
            try:
                hf_test = OCRDataset.from_hf_dataset(root_str, split="test")
                test_lookup.update({s.sample_id: str(s.image_path) for s in hf_test.samples})
            except Exception:
                pass
        for r in eval_rows:
            sp = r["task"]
            if not Path(sp.image_path).exists() and sp.sample_id in test_lookup:
                sp.image_path = test_lookup[sp.sample_id]

    task_boosts = build_grounding_task_boosts(grounding_boost)
    adaptive_sampler = AdaptiveTaskSampler(
        ds,
        num_rows=num_train_rows,
        single_turn_prob=single_turn_prob,
        task_type_boosts=task_boosts,
    )
    train_rows = build_veriread_train_slots(num_rows=num_train_rows, seed=seed)
    print(
        f"[fw-rl] Prepared {len(train_rows)} adaptive train slots, {len(eval_rows)} eval tasks "
        f"(model={base_model}, renderer={renderer_name}, tier={training_tier}, adaptive_rebalance=True, "
        f"tight_grounding_weight={tight_grounding_weight}, grounding_boost={grounding_boost})",
        flush=True,
    )

    vr_cfg = FireworksVeriReadConfig(
        renderer_name=renderer_name,
        max_turns=max_turns,
        max_tool_calls=max_tool_calls,
        enable_tools=True,
        single_turn_prob=single_turn_prob,
        max_image_side=max_image_side,
        max_prompt_tokens=max_seq_len,
        shape_reward=shape_reward,
        reward_scale=reward_scale,
        tight_grounding_weight=tight_grounding_weight,
        eval_max_completion_tokens=eval_max_completion_tokens,
        eval_transcript_log_path=str(log_dir / "eval_transcripts.jsonl"),
    )

    # Keep snapshot_prefix <= 10 chars so server-side checkpoint IDs stay within 17-char user limit
    cfg = Config(
        base_model=base_model,
        tokenizer_model=tokenizer_model,
        training_tier=training_tier,
        learning_rate=learning_rate,
        completions_per_prompt=completions_per_prompt,
        prompt_groups_per_step=prompt_groups_per_step,
        max_completion_tokens=max_completion_tokens,
        max_seq_len=max_seq_len,
        temperature=temperature,
        epochs=1,
        shuffle=False,
        seed=seed,
        max_rows=len(train_rows),
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        max_concurrency_rollout_sample=max_concurrency_rollout_sample,
        min_group_size=min_group_size,
        sample_timeout=1800.0,
        snapshot_prefix="vr-fw",
        log_path=str(log_dir),
        metrics_file=str(log_dir / "metrics.jsonl"),
        dcp_save_interval=dcp_save_interval,
        save_final_checkpoint=True,
        init_from_checkpoint=init_from_checkpoint or None,
        step_offset=step_offset,
        resolved_rows_offset=0 if step_offset > 0 else None,
    )

    stop_commit = threading.Event()

    def _commit_worker() -> None:
        while not stop_commit.wait(120.0):
            try:
                runs_vol.commit()
            except Exception:
                pass

    committer = threading.Thread(target=_commit_worker, daemon=True)
    committer.start()

    import math

    loop_eval_interval = (
        math.gcd(step_offset, evaluation_interval) if step_offset > 0 else evaluation_interval
    )
    result: dict[str, Any] = {}
    try:
        result = _run_with_free_tier_retry(
            lambda: async_rl_loop_serverless.main(
            cfg,
            rollout_fn_factory=functools.partial(
                make_veriread_rollout_fn, cfg=vr_cfg, adaptive_sampler=adaptive_sampler
            ),
            dynamic_filter_fn=has_reward_variance,
            evaluation_fn=(
                make_veriread_evaluation_fn(
                    eval_rows,
                    max_concurrency=eval_concurrency,
                    adaptive_sampler=adaptive_sampler,
                    skip_step=step_offset if step_offset > 0 else None,
                    eval_every_multiple=evaluation_interval if step_offset > 0 else None,
                )
                if eval_rows
                else None
            ),
            evaluation_interval=max(1, loop_eval_interval),
            rows=train_rows,
            )
        )
        (log_dir / "result.json").write_text(json.dumps(result, indent=2, default=str) + "\n")
        print(f"[fw-rl] Finished: {json.dumps(result, default=str)}", flush=True)
        return result
    finally:
        stop_commit.set()
        try:
            runs_vol.commit()
        except Exception:
            pass
        if cleanup_session:
            _delete_fw_session(api_key, result.get("training_session"))


@app.function(
    image=image,
    cpu=8.0,
    memory=16384,
    timeout=14400,
    volumes={"/data": data_vol, "/runs": runs_vol},
    secrets=secrets,
)
def eval_base_fireworks(
    run_name: str = "veriread-inkling2-small-fw-base-eval",
    base_model: str = "accounts/fireworks/models/inkling-2-small",
    dataset_root: str = "/data/ocr-rl-data",
    tokenizer_model: str = "thinkingmachines/Inkling-2-Small",
    renderer_name: str = "inkling2",
    training_tier: str = "free",
    max_completion_tokens: int = 16384,
    max_seq_len: int = 65536,
    max_turns: int = 9,
    max_tool_calls: int = 8,
    max_image_side: int = 1600,
    eval_max_rows: int = 305,
    eval_concurrency: int = 16,
    eval_manifest: str = "/data/eval_manifest_305.jsonl",
) -> dict[str, Any]:
    """Evaluate base model (step-0 fresh LoRA init) on eval_manifest_305.jsonl at $0 on free tier."""
    import asyncio
    from types import SimpleNamespace

    for p in ("/opt/veriread", "/opt/fw_cookbook"):
        if p not in sys.path:
            sys.path.insert(0, p)

    from fireworks.training.sdk import FiretitanServiceClient
    from training.utils.supervised import load_tokenizer

    from veriread import OCRDataset
    from veriread.adapters.fireworks_adapter import (
        FireworksVeriReadConfig,
        build_veriread_eval_rows,
        make_veriread_evaluation_fn,
        make_veriread_rollout_fn,
    )

    api_key = os.environ["FIREWORKS_API_KEY"]
    log_dir = Path(f"/runs/{run_name}")
    log_dir.mkdir(parents=True, exist_ok=True)
    em_path: str = eval_manifest
    if not Path(em_path).exists() and dataset_root and "/" in dataset_root and not Path(dataset_root).exists():
        from huggingface_hub import hf_hub_download

        em_path = hf_hub_download(
            repo_id=dataset_root,
            repo_type="dataset",
            filename="eval_manifest_305.jsonl",
            token=os.environ.get("HF_TOKEN"),
        )
    eval_rows = build_veriread_eval_rows(
        em_path, max_rows=eval_max_rows if eval_max_rows > 0 else None
    )
    if eval_rows and any(not Path(r["task"].image_path).exists() for r in eval_rows):
        if dataset_root and not (Path(dataset_root) / "data").is_dir():
            hf_test = OCRDataset.from_hf_dataset(dataset_root, split="test")
            test_lookup = {s.sample_id: str(s.image_path) for s in hf_test.samples}
            for r in eval_rows:
                sp = r["task"]
                if not Path(sp.image_path).exists() and sp.sample_id in test_lookup:
                    sp.image_path = test_lookup[sp.sample_id]

    tokenizer = load_tokenizer(tokenizer_model, None, base_model=base_model)
    service = FiretitanServiceClient(
        api_key=api_key,
        base_url="https://api.fireworks.ai/training/v1/serverless",
    )
    session_name: str | None = None
    sampling_client: Any = None
    stop_commit = threading.Event()

    def _commit_worker() -> None:
        while not stop_commit.wait(120.0):
            try:
                runs_vol.commit()
            except Exception:
                pass

    committer = threading.Thread(target=_commit_worker, daemon=True)
    committer.start()

    try:
        tc = service.create_lora_training_client(
            base_model=base_model,
            rank=16,
            training_tier=training_tier,
        )
        session_name = service.training_session_name
        print(
            f"[fw-eval-base] Created session={service.training_session_id} "
            f"(n={len(eval_rows)}, max_tools={max_tool_calls}, max_turns={max_turns}, max_tok={max_completion_tokens})",
            flush=True,
        )
        snapshot = tc.save_weights_for_sampler("base-init").result().path
        sampling_client = service.create_sampling_client(
            model_path=snapshot,
            tokenizer=tokenizer,
        )

        setup = SimpleNamespace(
            sampler=sampling_client.deployment_sampler,
            tokenizer=tokenizer,
            tokenizer_id=tokenizer_model,
            base_model=base_model,
            sample_kwargs={},
        )
        vr_cfg = FireworksVeriReadConfig(
            renderer_name=renderer_name,
            max_turns=max_turns,
            max_tool_calls=max_tool_calls,
            enable_tools=True,
            max_image_side=max_image_side,
            max_prompt_tokens=max_seq_len,
            eval_max_completion_tokens=max_completion_tokens,
            eval_transcript_log_path=str(log_dir / "eval_transcripts.jsonl"),
        )
        rollout_fn = make_veriread_rollout_fn(setup, cfg=vr_cfg)
        eval_fn = make_veriread_evaluation_fn(eval_rows, max_concurrency=eval_concurrency)

        t0 = time.time()
        metrics = asyncio.run(eval_fn(0, rollout_fn))
        metrics["eval/wall_time"] = time.time() - t0
        metrics["step"] = 0
        metrics["config"] = {
            "base_model": base_model,
            "renderer_name": renderer_name,
            "max_turns": max_turns,
            "max_tool_calls": max_tool_calls,
            "max_completion_tokens": max_completion_tokens,
        }
        (log_dir / "eval_base_results.json").write_text(
            json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
        )
        print(f"[fw-eval-base] Done: eval/total={metrics['eval/total']:.4f}", flush=True)
        return metrics
    finally:
        stop_commit.set()
        if sampling_client is not None:
            try:
                sampling_client.close()
            except Exception:
                pass
        _delete_fw_session(api_key, session_name)
        try:
            runs_vol.commit()
        except Exception:
            pass


@app.local_entrypoint()
def main(
    mode: str = "smoke",
    run_name: str = "",
    base_model: str = "accounts/fireworks/models/inkling-2-small",
    dataset_root: str = "/data/ocr-rl-data",
    tokenizer_model: str = "thinkingmachines/Inkling-2-Small",
    renderer_name: str = "inkling2",
    training_tier: str = "free",
    num_train_rows: int = 8000,
    prompt_groups_per_step: int = 8,
    completions_per_prompt: int = 4,
    max_concurrency: int = 16,
    max_completion_tokens: int = 10240,
    eval_max_completion_tokens: int = 16384,
    max_turns: int = 9,
    max_tool_calls: int = 8,
    single_turn_prob: float = 0.30,
    tight_grounding_weight: float = 0.55,
    grounding_boost: float = 1.5,
    lora_rank: int = 32,
    learning_rate: float = 5e-5,
    dcp_save_interval: int = 10,
    evaluation_interval: int = 25,
    eval_max_rows: int = 305,
    seed: int = 0,
    init_from_checkpoint: str = "",
    step_offset: int = 0,
    cleanup_session: bool = True,
) -> None:
    import zlib
    if mode == "smoke":
        rname = run_name or "veriread-inkling2-small-fw-smoke"
        eff_seed = int(seed) if int(seed) > 0 else 42
        res = train_fireworks_rl.remote(
            run_name=rname,
            base_model=base_model,
            dataset_root=dataset_root,
            tokenizer_model=tokenizer_model,
            renderer_name="inkling2_disable_thinking",
            training_tier=training_tier,
            num_train_rows=4,
            prompt_groups_per_step=2,
            completions_per_prompt=2,
            min_group_size=2,
            max_concurrency_rollout_sample=4,
            max_completion_tokens=1024,
            lora_rank=16,
            lora_alpha=32,
            learning_rate=1e-5,
            dcp_save_interval=0,
            evaluation_interval=1,
            eval_max_rows=4,
            eval_concurrency=4,
            max_turns=3,
            max_tool_calls=2,
            single_turn_prob=0.5,
            tight_grounding_weight=tight_grounding_weight,
            grounding_boost=grounding_boost,
            seed=eff_seed,
            cleanup_session=True,
        )
        print("Smoke result:", json.dumps(res, indent=2, default=str))
    elif mode == "eval_base":
        rname = run_name or "veriread-inkling2-small-fw-base-eval"
        call = eval_base_fireworks.spawn(
            run_name=rname,
            base_model=base_model,
            dataset_root=dataset_root,
            tokenizer_model=tokenizer_model,
            renderer_name=renderer_name,
            training_tier=training_tier,
            max_completion_tokens=max_completion_tokens,
            max_turns=max_turns,
            max_tool_calls=max_tool_calls,
            eval_max_rows=eval_max_rows,
        )
        print(f"Spawned detached base-eval call: {call.object_id} (run={rname})")
    elif mode == "train":
        rname = run_name or "veriread-inkling2-small-fw-free"
        eff_seed = int(seed) if int(seed) > 0 else ((zlib.crc32(rname.encode("utf-8")) % 900_000) + 1000 if init_from_checkpoint else 42)
        call = train_fireworks_rl.spawn(
            run_name=rname,
            base_model=base_model,
            dataset_root=dataset_root,
            tokenizer_model=tokenizer_model,
            renderer_name=renderer_name,
            training_tier=training_tier,
            num_train_rows=num_train_rows,
            prompt_groups_per_step=prompt_groups_per_step,
            completions_per_prompt=completions_per_prompt,
            min_group_size=max(2, completions_per_prompt // 2),
            max_concurrency_rollout_sample=max_concurrency,
            max_completion_tokens=max_completion_tokens,
            eval_max_completion_tokens=eval_max_completion_tokens,
            max_turns=max_turns,
            max_tool_calls=max_tool_calls,
            single_turn_prob=single_turn_prob,
            tight_grounding_weight=tight_grounding_weight,
            grounding_boost=grounding_boost,
            lora_rank=lora_rank,
            lora_alpha=lora_rank,
            learning_rate=learning_rate,
            dcp_save_interval=dcp_save_interval,
            evaluation_interval=evaluation_interval,
            eval_max_rows=eval_max_rows,
            seed=eff_seed,
            init_from_checkpoint=init_from_checkpoint,
            step_offset=step_offset,
            cleanup_session=cleanup_session,
        )
        print(
            f"Spawned detached training call: {call.object_id} "
            f"(run={rname}, seed={eff_seed}, tight_grounding_weight={tight_grounding_weight}, grounding_boost={grounding_boost})"
        )
    else:
        raise ValueError(f"Unknown mode {mode!r}; expected 'smoke', 'eval_base', or 'train'")
