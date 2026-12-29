"""Thin adapters connecting MultiTurnOCREnv to Tinker (TML), OpenEnv, OpenRouter rollouts, and TRL."""
from .openenv_adapter import (
    HAS_OPENENV,
    VeriReadAction,
    VeriReadObservation,
    VeriReadOpenEnv,
    VeriReadOpenEnvClient,
    VeriReadState,
    create_openenv_app,
)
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
    "HAS_OPENENV",
    "HAS_TINKER_COOKBOOK",
    "OCREnvGroupBuilder",
    "OCRMessageEnv",
    "OCRRLDataset",
    "OCRRLDatasetBuilder",
    "VeriReadAction",
    "VeriReadObservation",
    "VeriReadOpenEnv",
    "VeriReadOpenEnvClient",
    "VeriReadState",
    "build_tinker_renderer",
    "create_openenv_app",
    "make_trl_reward_fn",
    "run_episode_openrouter",
]
