"""OpenEnv (openenv-core / Hugging Face RL Environments) adapter for VeriRead.

Provides:
  - ``VeriReadAction``, ``VeriReadObservation``, ``VeriReadState`` (Pydantic OpenEnv types)
  - ``VeriReadOpenEnv``: ``openenv.core.env_server.interfaces.Environment`` wrapper around ``MultiTurnOCREnv``
  - ``VeriReadOpenEnvClient``: ``openenv.core.env_client.EnvClient`` HTTP/WebSocket client
  - ``create_openenv_app``: FastAPI ASGI factory powered by ``openenv.core.env_server.http_server.create_app``

Works seamlessly when ``openenv-core`` is installed (``pip install -e ".[openenv]"``) and falls back to
lightweight Pydantic base classes when ``openenv-core`` is absent so core imports and unit tests never break.
"""
from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from ..curriculum import CurriculumScheduler
from ..dataset import OCRDataset
from ..env import MultiTurnOCREnv
from ..formats import OutputFormat
from ..tasks import TaskGenerator, TaskSpec, TaskType

try:
    from openenv.core.client_types import StepResult as OpenEnvStepResult
    from openenv.core.env_client import EnvClient as _OpenEnvClientBase
    from openenv.core.env_server.http_server import create_app as _openenv_create_app
    from openenv.core.env_server.interfaces import Environment as _OpenEnvBase
    from openenv.core.env_server.types import (
        Action as _OpenEnvActionBase,
        Observation as _OpenEnvObservationBase,
        State as _OpenEnvStateBase,
    )

    HAS_OPENENV = True
except ImportError:
    HAS_OPENENV = False
    _openenv_create_app = None

    class _OpenEnvActionBase(BaseModel):  # type: ignore[no-redef]
        metadata: dict[str, Any] = Field(default_factory=dict)

    class _OpenEnvObservationBase(BaseModel):  # type: ignore[no-redef]
        done: bool = False
        reward: float | None = None
        metadata: dict[str, Any] = Field(default_factory=dict)

    class _OpenEnvStateBase(BaseModel):  # type: ignore[no-redef]
        episode_id: str | None = None
        step_count: int = 0

    class _OpenEnvBase:  # type: ignore[no-redef]
        pass

    @dataclass
    class OpenEnvStepResult:  # type: ignore[no-redef]
        observation: Any
        reward: float | None = None
        done: bool = False

    class _OpenEnvClientBase:  # type: ignore[no-redef]
        def __init__(self, base_url: str = "http://localhost:8000", **kwargs: Any):
            self.base_url = base_url.rstrip("/")

        def __class_getitem__(cls, _item: Any) -> type:
            return cls


class VeriReadAction(_OpenEnvActionBase):
    """Action sent to VeriReadOpenEnv.

    Supply either:
      - ``response``: raw final answer text OR a ``<tool_call>{"name": ..., "arguments": ...}</tool_call>`` string
      - ``tool_name`` (+ optional ``tool_arguments``): structured visual tool invocation
    """

    response: str = Field(
        default="",
        description="Model output text (either a <tool_call>...</tool_call> block or the final answer).",
    )
    tool_name: str | None = Field(
        default=None,
        description="Optional structured visual tool name (e.g. 'crop_zoom', 'rotate_view', 'grid_overlay').",
    )
    tool_arguments: dict[str, Any] | None = Field(
        default=None,
        description="Optional JSON arguments for ``tool_name``.",
    )

    def to_env_action(self) -> str:
        if self.tool_name:
            payload = {"name": self.tool_name, "arguments": self.tool_arguments or {}}
            return f"<tool_call>{json.dumps(payload, ensure_ascii=False)}</tool_call>"
        return self.response


class VeriReadObservation(_OpenEnvObservationBase):
    """Observation returned by VeriReadOpenEnv.reset() and step()."""

    task_id: str = Field(default="", description="Unique task identifier for this episode.")
    prompt: str = Field(default="", description="User instruction or turn feedback prompt.")
    system_prompt: str = Field(default="", description="System prompt describing visual tools and format rules.")
    image_data_url: str | None = Field(
        default=None,
        description="Base64 PNG data URL of the initial image or latest visual tool output.",
    )
    tools: list[dict[str, Any]] = Field(
        default_factory=list,
        description="OpenAI-style JSON schemas for available visual inspection tools on this turn.",
    )
    tool_feedback: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Per-tool execution feedback from the most recent turn.",
    )
    turn: int = Field(default=0, description="Current turn index (0 after reset).")
    max_turns: int = Field(default=5, description="Maximum turns allowed in the episode.")
    tool_calls_used: int = Field(default=0, description="Cumulative visual tool calls executed in this episode.")
    task_type: str = Field(default="", description="VeriRead task type (e.g. grounded_ocr, vqa_grounded, spot_text).")
    output_format: str = Field(default="", description="Requested output format (e.g. json_pixels, markdown).")
    truncated: bool = Field(default=False, description="True if episode ended by hitting max_turns on a tool call.")
    reward_breakdown: dict[str, Any] | None = Field(
        default=None,
        description="Decomposed verifiable reward components populated when done=True.",
    )


class VeriReadState(_OpenEnvStateBase):
    """Snapshot of the active VeriRead episode state."""

    task_id: str = ""
    sample_id: str = ""
    task_type: str = ""
    output_format: str = ""
    tool_calls_used: int = 0
    max_turns: int = 5
    done: bool = True


_DATASET_CACHE: dict[tuple[str, str, int | None], OCRDataset] = {}


def _load_default_dataset() -> OCRDataset:
    """Load and cache the VeriRead dataset configured via environment variables."""
    spec = os.environ.get("VERIREAD_DATASET", "visheratin/veriread")
    split = os.environ.get("VERIREAD_SPLIT", "train")
    max_samples_raw = os.environ.get("VERIREAD_MAX_SAMPLES", "").strip()
    max_samples = int(max_samples_raw) if max_samples_raw else None
    cache_key = (spec, split, max_samples)
    if cache_key in _DATASET_CACHE:
        return _DATASET_CACHE[cache_key]

    p = Path(spec)
    if p.is_file() and p.suffix == ".jsonl":
        ds = OCRDataset.from_manifest_jsonl(p, split=split or None, max_samples=max_samples)
        if len(ds) == 0 and split:
            ds = OCRDataset.from_manifest_jsonl(p, max_samples=max_samples)
    elif p.is_dir() and (p / "data").is_dir():
        ds = OCRDataset.from_hf_local_mirror(p, split=split or None, max_samples=max_samples)
    else:
        ds = OCRDataset.from_hf_dataset(spec, split=split, max_samples=max_samples)

    _DATASET_CACHE[cache_key] = ds
    return ds


class VeriReadOpenEnv(_OpenEnvBase):
    """OpenEnv-compliant wrapper around :class:`MultiTurnOCREnv`.

    Can be instantiated directly with an ``OCRDataset`` for Python usage/testing, or with zero arguments
    inside an OpenEnv HTTP/WebSocket server (reading ``VERIREAD_DATASET``, ``VERIREAD_SPLIT``,
    ``VERIREAD_MAX_TURNS``, ``VERIREAD_ENABLE_TOOLS``, ``VERIREAD_MAX_IMAGE_SIDE`` from env vars).
    """

    SUPPORTS_CONCURRENT_SESSIONS: bool = True

    def __init__(
        self,
        dataset: OCRDataset | None = None,
        max_turns: int | None = None,
        enable_tools: bool | None = None,
        max_image_side: int | None = None,
        prompt_split: str = "train",
        default_image_complexity: float | None = None,
        default_task_complexity: float | None = None,
    ):
        if hasattr(super(), "__init__"):
            try:
                super().__init__()
            except TypeError:
                pass
        ds = dataset if dataset is not None else _load_default_dataset()
        mt = max_turns if max_turns is not None else int(os.environ.get("VERIREAD_MAX_TURNS", "5"))
        et = (
            enable_tools
            if enable_tools is not None
            else os.environ.get("VERIREAD_ENABLE_TOOLS", "1").lower() not in {"0", "false", "no"}
        )
        mis = max_image_side if max_image_side is not None else int(os.environ.get("VERIREAD_MAX_IMAGE_SIDE", "1600"))

        self._env = MultiTurnOCREnv(
            dataset=ds,
            scheduler=CurriculumScheduler(),
            task_generator=TaskGenerator(dataset=ds, prompt_split=prompt_split),  # type: ignore[arg-type]
            max_turns=mt,
            enable_tools=et,
            max_image_side=mis,
        )
        self._default_ic = (
            default_image_complexity
            if default_image_complexity is not None
            else (
                float(os.environ["VERIREAD_IMAGE_COMPLEXITY"])
                if os.environ.get("VERIREAD_IMAGE_COMPLEXITY")
                else None
            )
        )
        self._default_tc = (
            default_task_complexity
            if default_task_complexity is not None
            else (
                float(os.environ["VERIREAD_TASK_COMPLEXITY"])
                if os.environ.get("VERIREAD_TASK_COMPLEXITY")
                else None
            )
        )
        self._state = VeriReadState(max_turns=mt, done=True)

    @property
    def state(self) -> VeriReadState:
        return self._state

    def reset(
        self,
        seed: int | None = None,
        episode_id: str | None = None,
        image_complexity: float | None = None,
        task_complexity: float | None = None,
        task_type: TaskType | None = None,
        output_format: OutputFormat | None = None,
        task_spec: TaskSpec | None = None,
        **kwargs: Any,
    ) -> VeriReadObservation:
        obs = self._env.reset(
            seed=seed,
            image_complexity=self._default_ic if image_complexity is None else image_complexity,
            task_complexity=self._default_tc if task_complexity is None else task_complexity,
            task_type=task_type,
            output_format=output_format,
            task_spec=task_spec,
        )
        task = self._env.current_task
        ep_id = episode_id or str(uuid.uuid4())
        self._state = VeriReadState(
            episode_id=ep_id,
            step_count=0,
            task_id=obs.task_id,
            sample_id=task.sample_id if task else "",
            task_type=task.task_type if task else "",
            output_format=task.output_format if task else "",
            tool_calls_used=0,
            max_turns=obs.max_turns,
            done=False,
        )
        return VeriReadObservation(
            task_id=obs.task_id,
            prompt=obs.user_prompt,
            system_prompt=obs.system_prompt,
            image_data_url=obs.image_data_url,
            tools=obs.tools,
            tool_feedback=obs.tool_feedback,
            turn=obs.turn,
            max_turns=obs.max_turns,
            tool_calls_used=0,
            task_type=self._state.task_type,
            output_format=self._state.output_format,
            done=False,
            reward=None,
            truncated=False,
            reward_breakdown=None,
            metadata=dict(obs.metadata),
        )

    def step(
        self,
        action: VeriReadAction | dict[str, Any] | str,
        timeout_s: float | None = None,
        **kwargs: Any,
    ) -> VeriReadObservation:
        if isinstance(action, str):
            act = VeriReadAction(response=action)
        elif isinstance(action, dict):
            act = VeriReadAction(**action)
        else:
            act = action

        res = self._env.step(act.to_env_action())
        self._state.step_count += 1
        self._state.tool_calls_used = int(res.info.get("tool_calls_used", self._state.tool_calls_used))
        is_done = bool(res.terminated or res.truncated)
        self._state.done = is_done

        if res.observation is not None:
            o = res.observation
            return VeriReadObservation(
                task_id=o.task_id,
                prompt=o.user_prompt,
                system_prompt=o.system_prompt,
                image_data_url=o.image_data_url,
                tools=o.tools,
                tool_feedback=o.tool_feedback,
                turn=o.turn,
                max_turns=o.max_turns,
                tool_calls_used=self._state.tool_calls_used,
                task_type=self._state.task_type,
                output_format=self._state.output_format,
                done=False,
                reward=float(res.reward),
                truncated=False,
                reward_breakdown=None,
                metadata={**o.metadata, **res.info},
            )

        return VeriReadObservation(
            task_id=self._state.task_id,
            prompt="",
            system_prompt="",
            image_data_url=None,
            tools=[],
            tool_feedback=[],
            turn=self._state.step_count,
            max_turns=self._state.max_turns,
            tool_calls_used=self._state.tool_calls_used,
            task_type=self._state.task_type,
            output_format=self._state.output_format,
            done=True,
            reward=float(res.reward),
            truncated=bool(res.truncated),
            reward_breakdown=res.info.get("reward_breakdown"),
            metadata=dict(res.info),
        )


class VeriReadOpenEnvClient(_OpenEnvClientBase[VeriReadAction, VeriReadObservation, VeriReadState]):  # type: ignore[misc]
    """OpenEnv HTTP/WebSocket client for talking to a running VeriRead OpenEnv server."""

    def _step_payload(self, action: VeriReadAction) -> dict[str, Any]:
        payload: dict[str, Any] = {"response": action.response}
        if action.tool_name is not None:
            payload["tool_name"] = action.tool_name
        if action.tool_arguments is not None:
            payload["tool_arguments"] = action.tool_arguments
        if action.metadata:
            payload["metadata"] = action.metadata
        return payload

    def _parse_result(self, payload: dict[str, Any]) -> OpenEnvStepResult:
        obs_data = dict(payload.get("observation", payload))
        reward = payload.get("reward", obs_data.get("reward"))
        done = bool(payload.get("done", obs_data.get("done", False)))
        obs_data["reward"] = reward
        obs_data["done"] = done
        obs = VeriReadObservation(**obs_data)
        return OpenEnvStepResult(observation=obs, reward=reward, done=done)

    def _parse_state(self, payload: dict[str, Any]) -> VeriReadState:
        return VeriReadState(**payload)


def create_openenv_app(
    env_factory: Any = VeriReadOpenEnv,
    max_concurrent_envs: int | None = None,
) -> Any:
    """Build the FastAPI/WebSocket OpenEnv server application.

    Requires ``openenv-core`` (install via ``pip install -e ".[openenv]"``).
    """
    if not HAS_OPENENV or _openenv_create_app is None:
        raise ImportError(
            "openenv-core is required to launch the OpenEnv HTTP/WebSocket server. "
            'Install with: pip install -e ".[openenv]"'
        )
    kwargs: dict[str, Any] = {"env_name": "veriread"}
    if max_concurrent_envs is not None:
        kwargs["max_concurrent_envs"] = max_concurrent_envs
    return _openenv_create_app(env_factory, VeriReadAction, VeriReadObservation, **kwargs)


__all__ = [
    "HAS_OPENENV",
    "VeriReadAction",
    "VeriReadObservation",
    "VeriReadOpenEnv",
    "VeriReadOpenEnvClient",
    "VeriReadState",
    "create_openenv_app",
]
