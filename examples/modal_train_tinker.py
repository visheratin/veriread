"""
Modal CPU launcher for training VLMs (Inkling-2-Mini / Qwen3.6-VL) on `ocr_rl_env` via Tinker.

Architecture:
  - Modal runs a cheap CPU-only container (no GPU needed) with two persistent Volumes:
      * `ocr-rl-data` mounted at `/data` (cached `visheratin/ocr-rl-data` images + GT + eval manifest)
      * `ocr-rl-runs` mounted at `/runs` (Tinker training logs, metrics.jsonl, rollout summaries)
  - Tinker's cloud GPUs execute all model sampling, forward/backward, and LoRA optim_step calls.

Setup:
    pip install modal
    modal secret create --force ocr-rl-tinker-secrets \
        TINKER_API_KEY="$TINKER_API_KEY" \
        HF_TOKEN="$HF_TOKEN"

Usage:
    # 1. Sync image dataset + GT into persistent Modal Volume (run once)
    modal run examples/modal_train_tinker.py --mode sync

    # 2. Quick 2-batch end-to-end smoke test on Inkling-2-Mini
    modal run examples/modal_train_tinker.py --mode smoke

    # 3. Full detached RL training run (up to 24h per job)
    modal run --detach examples/modal_train_tinker.py --mode train \
        --num-batches 500 --batch-size 16 --group-size 8
"""
from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path
from typing import Any

import modal

APP_NAME = "ocr-rl-tinker"
SECRET_NAME = "ocr-rl-tinker-secrets"
DATA_VOLUME_NAME = "ocr-rl-data"
RUNS_VOLUME_NAME = "ocr-rl-runs"

_LOCAL_PKG_DIR = Path(__file__).resolve().parents[1]

app = modal.App(APP_NAME)
data_vol = modal.Volume.from_name(DATA_VOLUME_NAME, create_if_missing=True)
runs_vol = modal.Volume.from_name(RUNS_VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "libgl1", "libglib2.0-0")
    # tml-renderers requires PyTorch >= 2.10; CPU wheel is sufficient since GPUs run on Tinker.
    .pip_install(
        "torch>=2.10.0",
        extra_index_url="https://download.pytorch.org/whl/cpu",
    )
    .pip_install(
        "tinker",
        "tinker-cookbook<0.9.0",
        "tml-renderers",
        "chz",
        "datasets>=2.20.0",
        "pyarrow>=16.0.0",
        "huggingface_hub>=0.24.0",
        "hf_transfer>=0.1.8",
        "pydantic>=2.6.0",
        "pillow>=10.0.0",
    )
    .env({
        "PYTHONPATH": "/opt/ocr_rl_env",
        "TINKER_COOKBOOK_RUNS_DIR": "/runs",
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
        "HF_HOME": "/tmp/hf_cache",
    })
    .add_local_dir(str(_LOCAL_PKG_DIR), remote_path="/opt/ocr_rl_env")
)

secrets = [modal.Secret.from_name(SECRET_NAME)]


@app.function(
    image=image,
    cpu=16.0,
    memory=32768,
    timeout=14400,
    volumes={"/data": data_vol},
    secrets=secrets,
)
def sync_dataset(
    repo_id: str = "visheratin/ocr-rl-data",
    codes: str = "",
    include_videos: bool = False,
    n_eval_tasks: int = 200,
    seed: int = 42,
) -> dict:
    """Fast download of `visheratin/ocr-rl-data` via local NVMe + hf_transfer, then parallel copy into Modal Volume."""
    import shutil
    import time
    from concurrent.futures import ThreadPoolExecutor
    from huggingface_hub import snapshot_download

    sys.path.insert(0, "/opt/ocr_rl_env")
    from veriread import OCRDataset, build_eval_manifest

    t0 = time.time()
    vol_dir = Path("/data/ocr-rl-data")
    vol_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path("/tmp/ocr-rl-data")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    allow_patterns: list[str] | None = None
    ignore_patterns: list[str] = ["*.mp4", "*.webm", "*.mov", "*.mkv"] if not include_videos else []

    if codes.strip():
        code_list = [c.strip() for c in codes.split(",") if c.strip()]
        allow_patterns = []
        for c in code_list:
            allow_patterns.extend([f"data/{c}/*", f"gt/{c}/*", f"metadata/{c}/*"])
    elif not include_videos:
        for i in range(1, 15):
            ignore_patterns.extend([f"data/C{i}/*", f"gt/C{i}/*", f"metadata/C{i}/*"])

    print(f"[sync] Fast downloading {repo_id} -> local NVMe {tmp_dir} (hf_transfer=1, workers=64, codes={codes or 'ALL_IMAGES'})...")
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=str(tmp_dir),
        token=os.environ.get("HF_TOKEN"),
        allow_patterns=allow_patterns,
        ignore_patterns=ignore_patterns,
        max_workers=64,
    )
    t_dl = time.time() - t0
    print(f"[sync] Local NVMe download finished in {t_dl:.1f}s. Copying to Modal Volume {vol_dir}...")

    # Copy downloaded files (excluding .cache) into persistent Volume in parallel
    files_to_copy: list[tuple[Path, Path]] = []
    dirs_needed: set[Path] = set()
    for p in tmp_dir.rglob("*"):
        if ".cache" in p.parts:
            continue
        if p.is_file():
            rel = p.relative_to(tmp_dir)
            dst = vol_dir / rel
            if not dst.exists() or dst.stat().st_size != p.stat().st_size:
                dirs_needed.add(dst.parent)
                files_to_copy.append((p, dst))

    for d in sorted(dirs_needed):
        d.mkdir(parents=True, exist_ok=True)

    def _copy_one(pair: tuple[Path, Path]) -> None:
        shutil.copyfile(pair[0], pair[1])

    with ThreadPoolExecutor(max_workers=32) as ex:
        list(ex.map(_copy_one, files_to_copy))

    t_cp = time.time() - t0 - t_dl
    print(f"[sync] Copied {len(files_to_copy)} files to Volume in {t_cp:.1f}s. Building eval manifest...")

    ds = OCRDataset.from_hf_local_mirror(vol_dir)
    val_ds = ds.filter_split("val")
    eval_src = val_ds if len(val_ds) >= 20 else ds
    eval_path = Path("/data/eval_manifest.jsonl")
    specs = build_eval_manifest(eval_src, eval_path, n_tasks=min(n_eval_tasks, max(1, len(eval_src))), seed=seed)

    data_vol.commit()
    summary = {
        "total_samples": len(ds),
        "train_samples": len(ds.filter_split("train")),
        "val_samples": len(val_ds),
        "test_samples": len(ds.filter_split("test")),
        "eval_manifest_tasks": len(specs),
        "eval_manifest_path": str(eval_path),
        "download_s": round(t_dl, 1),
        "copy_s": round(t_cp, 1),
    }
    print("[sync] Complete:", summary)
    return summary


@app.function(
    image=image,
    cpu=4.0,
    memory=16384,
    timeout=86400,
    volumes={"/data": data_vol, "/runs": runs_vol},
    secrets=secrets,
)
def train_rl(
    model_name: str = "thinkingmachines/Inkling-2-Mini:peft:65536:free",
    dataset_root: str = "/data/ocr-rl-data",
    renderer_name: str | None = None,
    thinking_effort: float | None = 0.9,
    training_efforts: str = "0.9",
    eval_thinking_effort: float | None = 0.9,
    run_name: str = "ocr-rl-inkling2-mini",
    lora_rank: int = 32,
    learning_rate: float = 5e-5,
    num_substeps: int = 1,
    kl_penalty_coef: float = 0.0,
    batch_size: int = 8,
    group_size: int = 4,
    num_batches: int = 1000,
    max_tokens: int = 10240,
    eval_max_tokens: int = 0,
    max_turns: int = 9,
    max_tool_calls: int = 8,
    enable_tools: bool = True,
    single_turn_prob: float = 0.30,
    shape_reward: bool = False,
    reward_scale: float = 1.0,
    tight_grounding_weight: float = 0.55,
    grounding_boost: float = 1.5,
    min_group_reward_std: float = 0.0,
    image_complexity_start: float = 0.35,
    image_complexity_end: float = 0.88,
    task_complexity_start: float = 0.35,
    task_complexity_end: float = 0.92,
    task_complexity_std: float = 0.22,
    hard_task_prob: float = 0.20,
    curriculum_window: float = 0.25,
    remove_constant_reward_groups: bool = True,
    seed: int = 42,
    save_every: int = 25,
    eval_every: int = 25,
    max_keep_checkpoints: int = 4,
    loss_fn: str = "cispo",
    use_eval_manifest: bool = True,
    use_quality_filter: bool = True,
    adaptive_rebalance: bool = True,
    load_checkpoint_path: str = "",
) -> dict:
    """Run multi-turn OCR RL training on Modal CPU using Tinker's GPU training API."""
    sys.path.insert(0, "/opt/ocr_rl_env")
    import inspect
    import json
    import tinker
    from tinker_cookbook.rl import train

    from veriread.adapters.tinker_adapter import OCRRLDatasetBuilder

    data_root = dataset_root or "/data/ocr-rl-data"
    is_local_mirror = (Path(data_root) / "data").is_dir()
    eval_manifest: str | None = None
    if use_eval_manifest:
        if Path("/data/eval_manifest_305.jsonl").exists():
            eval_manifest = "/data/eval_manifest_305.jsonl"
        elif Path("/data/eval_manifest.jsonl").exists():
            eval_manifest = "/data/eval_manifest.jsonl"
        elif not is_local_mirror and "/" in data_root and not Path(data_root).exists():
            try:
                from huggingface_hub import hf_hub_download

                eval_manifest = hf_hub_download(
                    repo_id=data_root,
                    repo_type="dataset",
                    filename="eval_manifest_305.jsonl",
                    token=os.environ.get("HF_TOKEN"),
                )
            except Exception:
                eval_manifest = None
    quality_flags = "/data/quality_flags.jsonl" if (use_quality_filter and Path("/data/quality_flags.jsonl").exists()) else None
    exclude_ids_path = "/data/test_set_305.json" if Path("/data/test_set_305.json").exists() else None
    log_path = f"/runs/{run_name}"
    Path(log_path).mkdir(parents=True, exist_ok=True)

    efforts_tuple: tuple[float, ...] | None = (
        tuple(float(x.strip()) for x in training_efforts.split(",") if x.strip())
        if training_efforts and training_efforts.strip()
        else None
    )

    dataset_builder = OCRRLDatasetBuilder(
        dataset_root=data_root,
        is_manifest_jsonl=data_root.endswith(".jsonl") and Path(data_root).is_file(),
        eval_manifest_path=eval_manifest,
        model_name=model_name,
        renderer_name=renderer_name,
        thinking_effort=thinking_effort,
        training_efforts=efforts_tuple,
        eval_thinking_effort=eval_thinking_effort,
        batch_size=batch_size,
        group_size=group_size,
        num_batches=num_batches,
        seed=seed,
        image_complexity_start=image_complexity_start,
        image_complexity_end=image_complexity_end,
        task_complexity_start=task_complexity_start,
        task_complexity_end=task_complexity_end,
        task_complexity_std=task_complexity_std,
        hard_task_prob=hard_task_prob,
        curriculum_window=curriculum_window,
        max_turns=max_turns,
        max_tool_calls=max_tool_calls,
        enable_tools=enable_tools,
        single_turn_prob=single_turn_prob,
        shape_reward=shape_reward,
        reward_scale=reward_scale,
        tight_grounding_weight=tight_grounding_weight,
        grounding_boost=grounding_boost,
        min_group_reward_std=min_group_reward_std,
        quality_flags_path=quality_flags,
        exclude_sample_ids_path=exclude_ids_path,
        eval_transcript_log_path=f"{log_path}/eval_transcripts.jsonl",
        gold_only=bool(quality_flags),
        adaptive_rebalance=adaptive_rebalance,
    )

    kl_ref = (
        train.KLReferenceConfig(base_model=model_name, load_checkpoint_path=None)
        if kl_penalty_coef > 0.0
        else None
    )

    resolved_ckpt: str | None = load_checkpoint_path.strip() or None
    if resolved_ckpt and "," in resolved_ckpt:
        # Comma-separated fallback list: pick the first checkpoint that still exists on Tinker
        candidates = [c.strip() for c in resolved_ckpt.split(",") if c.strip()]
        resolved_ckpt = candidates[-1]
        try:
            rc = tinker.RestClient()
            avail: set[str] = set()
            offset = 0
            while True:
                resp = rc.list_user_checkpoints(limit=100, offset=offset).result()
                for c in getattr(resp, "checkpoints", []):
                    tp = getattr(c, "tinker_path", None)
                    if tp:
                        avail.add(tp)
                if len(getattr(resp, "checkpoints", [])) < 100:
                    break
                offset += 100
            for cand in candidates:
                if cand in avail:
                    resolved_ckpt = cand
                    break
            print(f"[train_rl] Checkpoint resolution: requested={candidates} -> selected={resolved_ckpt}", flush=True)
        except Exception as exc:
            print(f"[train_rl] Checkpoint probe failed ({exc}); using first candidate {candidates[0]}", flush=True)
            resolved_ckpt = candidates[0]

    cfg_kwargs: dict[str, Any] = dict(
        recipe_name="veriread",
        learning_rate=learning_rate,
        num_substeps=num_substeps,
        kl_penalty_coef=kl_penalty_coef,
        kl_reference_config=kl_ref,
        dataset_builder=dataset_builder,
        model_name=model_name,
        load_checkpoint_path=resolved_ckpt,
        lora_rank=lora_rank,
        max_tokens=max_tokens,
        log_path=log_path,
        save_every=save_every,
        eval_every=eval_every,
        loss_fn=loss_fn,
        remove_constant_reward_groups=remove_constant_reward_groups,
    )
    if eval_max_tokens > 0:
        try:
            if "eval_max_tokens" in inspect.signature(train.Config).parameters:
                cfg_kwargs["eval_max_tokens"] = eval_max_tokens
        except Exception:
            pass
    cfg = train.Config(**cfg_kwargs)

    print(
        f"[train_rl] Starting Tinker RL run '{run_name}' on {model_name} (ckpt={resolved_ckpt}) "
        f"(batch_size={batch_size}, lr={learning_rate}, substeps={num_substeps}, kl={kl_penalty_coef}, "
        f"max_tokens={max_tokens}, max_turns={max_turns}, max_tool_calls={max_tool_calls}, "
        f"adaptive_rebalance={adaptive_rebalance}, "
        f"shape_r={shape_reward}x{reward_scale}, min_std={min_group_reward_std}, "
        f"save_every={save_every}, eval_every={eval_every}, "
        f"keep_ckpts={max_keep_checkpoints}, quality_flags={quality_flags}, eval={eval_manifest}, "
        f"exclude_test={exclude_ids_path}, single_turn_prob={single_turn_prob}, "
        f"efforts={efforts_tuple}, eval_effort={eval_thinking_effort}, "
        f"tc={task_complexity_start}->{task_complexity_end}±{task_complexity_std}, "
        f"hard_p={hard_task_prob}, remove_const={remove_constant_reward_groups}) -> {log_path}"
    )

    def _prune_old_checkpoints() -> None:
        if max_keep_checkpoints <= 0:
            return
        ckpts_file = Path(log_path) / "checkpoints.jsonl"
        if not ckpts_file.exists():
            return
        try:
            rows = [json.loads(l) for l in ckpts_file.read_text(encoding="utf-8").splitlines() if l.strip()]
            if len(rows) <= max_keep_checkpoints:
                return
            to_drop = rows[:-max_keep_checkpoints]
            to_keep = rows[-max_keep_checkpoints:]
            rc = tinker.RestClient()
            for c in to_drop:
                for key in ("state_path", "sampler_path"):
                    tp = c.get(key)
                    if tp:
                        try:
                            rc.delete_checkpoint_from_tinker_path(tp).result()
                        except Exception:
                            pass
            ckpts_file.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in to_keep) + "\n",
                encoding="utf-8",
            )
            print(f"[train_rl] Auto-pruned {len(to_drop)} old Tinker checkpoints; kept {[r.get('name') for r in to_keep]}", flush=True)
        except Exception:
            pass

    async def _run_with_periodic_commit() -> None:
        stop_ev = asyncio.Event()

        async def _commit_loop() -> None:
            while not stop_ev.is_set():
                try:
                    await asyncio.wait_for(stop_ev.wait(), timeout=120.0)
                except asyncio.TimeoutError:
                    try:
                        await asyncio.to_thread(_prune_old_checkpoints)
                        await asyncio.to_thread(runs_vol.commit)
                    except Exception:
                        pass

        committer = asyncio.create_task(_commit_loop())
        try:
            await train.main(cfg)
        finally:
            stop_ev.set()
            committer.cancel()
            try:
                await committer
            except asyncio.CancelledError:
                pass
            _prune_old_checkpoints()
            runs_vol.commit()

    asyncio.run(_run_with_periodic_commit())

    return {"run_name": run_name, "log_path": log_path, "model_name": model_name}


@app.function(
    image=image,
    cpu=4.0,
    memory=16384,
    timeout=86400,
    volumes={"/data": data_vol, "/runs": runs_vol},
    secrets=secrets,
)
def sync_and_train_rl(
    codes: str = "",
    model_name: str = "thinkingmachines/Inkling-2-Mini:peft:65536:free",
    run_name: str = "ocr-rl-inkling2-mini",
    batch_size: int = 16,
    group_size: int = 8,
    num_batches: int = 500,
    max_tokens: int = 32768,
    learning_rate: float = 6e-5,
    lora_rank: int = 32,
    max_turns: int = 5,
    thinking_effort: float = 0.9,
    training_efforts: str = "0.25,0.5,0.75,0.9",
    eval_thinking_effort: float = 0.9,
) -> dict:
    """Server-side Modal pipeline: sync all image categories to /data, then run Tinker RL training."""
    sync_res = sync_dataset.local(codes=codes)
    train_res = train_rl.local(
        model_name=model_name,
        run_name=run_name,
        batch_size=batch_size,
        group_size=group_size,
        num_batches=num_batches,
        max_tokens=max_tokens,
        learning_rate=learning_rate,
        lora_rank=lora_rank,
        max_turns=max_turns,
        thinking_effort=thinking_effort,
        training_efforts=training_efforts,
        eval_thinking_effort=eval_thinking_effort,
    )
    return {"sync": sync_res, "train": train_res}


@app.function(
    image=image,
    cpu=4,
    memory=8192,
    timeout=1800,
    volumes={"/data": data_vol},
    secrets=secrets,
)
def build_eval_305(seed: int = 2026) -> dict:
    """Sync test_set_305.json + updated GT files from HF Hub and build clean /data/eval_manifest_305.jsonl."""
    sys.path.insert(0, "/opt/ocr_rl_env")
    import json
    import random
    import shutil
    from collections import Counter
    from huggingface_hub import hf_hub_download, snapshot_download
    from veriread.dataset import OCRDataset
    from veriread.tasks import TaskGenerator

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    data_root = Path("/data/ocr-rl-data")

    # 1. Download latest test_set_305.json from HF dataset repo
    ts_path = hf_hub_download(
        repo_id="visheratin/ocr-rl-data",
        repo_type="dataset",
        filename="test_set_305.json",
        token=token,
        force_download=True,
    )
    shutil.copy2(ts_path, "/data/test_set_305.json")
    raw_ts = json.loads(Path("/data/test_set_305.json").read_text(encoding="utf-8"))
    items = raw_ts.get("items", raw_ts) if isinstance(raw_ts, dict) else raw_ts
    test_ids = {x["sample_id"] for x in items}
    test_codes = sorted({x["code"] for x in items})
    print(f"[build_eval_305] Loaded test_set_305.json: {len(test_ids)} IDs across {len(test_codes)} categories")

    # 2. Refresh metadata.jsonl & gt/*.json for all 61 categories so the 110 manual GT fixes are synced
    snapshot_download(
        repo_id="visheratin/ocr-rl-data",
        repo_type="dataset",
        local_dir=str(data_root),
        allow_patterns=["*/metadata.jsonl", "*/gt/*.json", "test_set_305.json"],
        token=token,
        max_workers=8,
    )
    print("[build_eval_305] Synced updated metadata.jsonl and gt/*.json from HF Hub")

    # 3. Load dataset and filter strictly to the 305 curated test IDs
    full_ds = OCRDataset.from_hf_local_mirror(data_root)
    by_sid = {s.sample_id: s for s in full_ds.samples}
    test_samples = [by_sid[x["sample_id"]] for x in items if x["sample_id"] in by_sid]
    print(f"[build_eval_305] Matched {len(test_samples)} / {len(items)} test samples on disk")

    # 4. Generate 1 deterministic, high-signal eval task per test image across complexity tiers 0.35..0.95
    rng = random.Random(seed)
    gen = TaskGenerator(dataset=full_ds, prompt_split="eval")
    tc_grid = [0.35, 0.52, 0.68, 0.80, 0.92]  # 5 complexity tiers across the 5 images per category
    per_cat_idx: dict[str, int] = {}
    specs = []
    task_counts = Counter()
    fmt_counts = Counter()
    for sample in test_samples:
        ci = per_cat_idx.get(sample.code, 0)
        per_cat_idx[sample.code] = ci + 1
        tc = tc_grid[ci % len(tc_grid)]
        spec = gen.generate(sample, task_complexity=tc, rng=rng, prompt_split="eval")
        specs.append(spec.to_manifest_dict())
        task_counts[spec.task_type] += 1
        fmt_counts[spec.output_format] += 1

    out_path = Path("/data/eval_manifest_305.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for row in specs:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    data_vol.commit()
    print(f"[build_eval_305] Wrote {len(specs)} clean eval tasks -> {out_path}")
    print(f"[build_eval_305] Task mix: {dict(task_counts.most_common())}")
    print(f"[build_eval_305] Format mix: {dict(fmt_counts.most_common())}")
    return {
        "eval_tasks": len(specs),
        "categories": len(per_cat_idx),
        "tasks": dict(task_counts),
        "formats": dict(fmt_counts),
    }


@app.local_entrypoint()
def main(
    mode: str = "smoke",
    codes: str = "",
    model_name: str = "thinkingmachines/Inkling-2-Mini:peft:65536:free",
    dataset_root: str = "/data/ocr-rl-data",
    run_name: str = "ocr-rl-inkling2-mini",
    batch_size: int = 8,
    group_size: int = 4,
    num_batches: int = 1000,
    max_tokens: int = 10240,
    eval_max_tokens: int = 0,
    learning_rate: float = 5e-5,
    num_substeps: int = 1,
    kl_penalty_coef: float = 0.0,
    lora_rank: int = 32,
    max_turns: int = 9,
    max_tool_calls: int = 8,
    single_turn_prob: float = 0.30,
    shape_reward: bool = False,
    tight_grounding_weight: float = 0.55,
    grounding_boost: float = 1.5,
    thinking_effort: float = 0.9,
    training_efforts: str = "0.9",
    eval_thinking_effort: float = 0.9,
    adaptive_rebalance: bool = True,
    load_checkpoint_path: str = "",
    seed: int = 0,
) -> None:
    import zlib
    eff_seed = int(seed) if int(seed) > 0 else ((zlib.crc32(run_name.encode("utf-8")) % 900_000) + 1000 if load_checkpoint_path else 42)
    if mode == "sync":
        res = sync_dataset.remote(codes=codes)
        print("Sync result:", res)
    elif mode == "build_eval_305":
        res = build_eval_305.remote()
        print("Build eval 305 result:", res)
    elif mode == "smoke":
        res = train_rl.remote(
            model_name=model_name,
            dataset_root=dataset_root,
            run_name=f"{run_name}-smoke",
            batch_size=2,
            group_size=2,
            num_batches=2,
            max_tokens=max_tokens,
            eval_max_tokens=eval_max_tokens,
            max_turns=4,
            max_tool_calls=3,
            single_turn_prob=single_turn_prob,
            shape_reward=shape_reward,
            tight_grounding_weight=tight_grounding_weight,
            grounding_boost=grounding_boost,
            save_every=2,
            eval_every=0,
            use_eval_manifest=False,
            thinking_effort=thinking_effort,
            training_efforts=training_efforts,
            eval_thinking_effort=eval_thinking_effort,
            adaptive_rebalance=False,
            seed=eff_seed,
        )
        print("Smoke result:", res)
    elif mode == "train":
        call = train_rl.spawn(
            model_name=model_name,
            dataset_root=dataset_root,
            run_name=run_name,
            batch_size=batch_size,
            group_size=group_size,
            num_batches=num_batches,
            max_tokens=max_tokens,
            eval_max_tokens=eval_max_tokens,
            learning_rate=learning_rate,
            num_substeps=num_substeps,
            kl_penalty_coef=kl_penalty_coef,
            lora_rank=lora_rank,
            max_turns=max_turns,
            max_tool_calls=max_tool_calls,
            single_turn_prob=single_turn_prob,
            shape_reward=shape_reward,
            tight_grounding_weight=tight_grounding_weight,
            grounding_boost=grounding_boost,
            thinking_effort=thinking_effort,
            training_efforts=training_efforts,
            eval_thinking_effort=eval_thinking_effort,
            adaptive_rebalance=adaptive_rebalance,
            load_checkpoint_path=load_checkpoint_path,
            seed=eff_seed,
        )
        print(
            f"Spawned detached Modal train job: {call.object_id} "
            f"(seed={eff_seed}, tight_grounding_weight={tight_grounding_weight}, grounding_boost={grounding_boost})"
        )
    elif mode == "sync_and_train":
        call = sync_and_train_rl.spawn(
            codes=codes,
            model_name=model_name,
            run_name=run_name,
            batch_size=batch_size,
            group_size=group_size,
            num_batches=num_batches,
            max_tokens=max_tokens,
            learning_rate=learning_rate,
            lora_rank=lora_rank,
            max_turns=max_turns,
            thinking_effort=thinking_effort,
            training_efforts=training_efforts,
            eval_thinking_effort=eval_thinking_effort,
        )
        print("Spawned detached Modal job:", call.object_id)
    else:
        raise ValueError(f"Unknown mode {mode!r}; expected 'sync', 'build_eval_305', 'smoke', 'train', or 'sync_and_train'")
