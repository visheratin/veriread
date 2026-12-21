"""
Example launch script to train a VLM (Inkling-2-Mini or Qwen3.6-VL) on `ocr_rl_env`
using Thinking Machines Lab's Tinker platform (`tinker-cookbook`).

Prerequisites:
    pip install -e ./ocr_rl_env[tinker]
    export TINKER_API_KEY=...

Example:
    python ocr_rl_env/examples/train_tinker_rl.py \
        dataset_root=/path/to/local/ocr-rl-data \
        model_name=thinkingmachines/Inkling-2-Mini \
        log_path=~/tinker-runs/ocr-rl-inkling2
"""
from __future__ import annotations

import asyncio

import chz
from tinker_cookbook.rl import train

from veriread.adapters.tinker_adapter import OCRRLDatasetBuilder


@chz.chz
class CLIConfig:
    dataset_root: str
    is_manifest_jsonl: bool = False
    eval_manifest_path: str | None = None
    model_name: str = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
    renderer_name: str | None = None
    thinking_effort: float | None = 0.9
    training_efforts: tuple[float, ...] | None = (0.25, 0.5, 0.75, 0.9)
    eval_thinking_effort: float | None = 0.9
    log_path: str = "~/tinker-runs/ocr-rl-env"
    lora_rank: int = 32
    learning_rate: float = 6e-5
    batch_size: int = 16
    group_size: int = 8
    num_batches: int = 500
    max_tokens: int = 32768
    max_turns: int = 5
    enable_tools: bool = True
    image_complexity_start: float = 0.35
    image_complexity_end: float = 0.88
    task_complexity_start: float = 0.35
    task_complexity_end: float = 0.92
    task_complexity_std: float = 0.22
    hard_task_prob: float = 0.20
    curriculum_window: float = 0.25
    remove_constant_reward_groups: bool = True
    seed: int = 42
    save_every: int = 25
    eval_every: int = 25
    loss_fn: str = "cispo"


async def main(cli: CLIConfig) -> None:
    dataset_builder = OCRRLDatasetBuilder(
        dataset_root=cli.dataset_root,
        is_manifest_jsonl=cli.is_manifest_jsonl,
        eval_manifest_path=cli.eval_manifest_path,
        model_name=cli.model_name,
        renderer_name=cli.renderer_name,
        thinking_effort=cli.thinking_effort,
        training_efforts=cli.training_efforts,
        eval_thinking_effort=cli.eval_thinking_effort,
        batch_size=cli.batch_size,
        group_size=cli.group_size,
        num_batches=cli.num_batches,
        seed=cli.seed,
        image_complexity_start=cli.image_complexity_start,
        image_complexity_end=cli.image_complexity_end,
        task_complexity_start=cli.task_complexity_start,
        task_complexity_end=cli.task_complexity_end,
        task_complexity_std=cli.task_complexity_std,
        hard_task_prob=cli.hard_task_prob,
        curriculum_window=cli.curriculum_window,
        max_turns=cli.max_turns,
        enable_tools=cli.enable_tools,
    )

    cfg = train.Config(
        recipe_name="veriread",
        learning_rate=cli.learning_rate,
        dataset_builder=dataset_builder,
        model_name=cli.model_name,
        lora_rank=cli.lora_rank,
        max_tokens=cli.max_tokens,
        log_path=cli.log_path,
        save_every=cli.save_every,
        eval_every=cli.eval_every,
        loss_fn=cli.loss_fn,
        remove_constant_reward_groups=cli.remove_constant_reward_groups,
    )
    await train.main(cfg)


if __name__ == "__main__":
    cli_cfg = chz.entrypoint(CLIConfig)
    asyncio.run(main(cli_cfg))
