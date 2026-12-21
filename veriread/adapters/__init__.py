"""Thin adapters connecting MultiTurnOCREnv to Tinker (TML), OpenRouter rollouts, and TRL."""
from .openrouter_runner import run_episode_openrouter
from .tinker_adapter import (
    HAS_TINKER_COOKBOOK,
    OCREnvGroupBuilder,
    OCRMessageEnv,
    OCRRLDataset,
    OCRRLDatasetBuilder,
    build_tinker_renderer,
)
from .trl_adapter import make_trl_reward_fn

__all__ = [
    "HAS_TINKER_COOKBOOK",
    "OCREnvGroupBuilder",
    "OCRMessageEnv",
    "OCRRLDataset",
    "OCRRLDatasetBuilder",
    "build_tinker_renderer",
    "make_trl_reward_fn",
    "run_episode_openrouter",
]
