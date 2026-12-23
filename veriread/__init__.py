"""Standalone multi-turn RL environment for OCR, grounding, multi-format extraction, reasoning, and VQA."""
from .curriculum import CurriculumScheduler, CurriculumState
from .dataset import OCRDataset, OCRSample, assign_group_split
from .difficulty import ImageComplexityBreakdown, score_image_complexity
from .env import MultiTurnOCREnv, Observation, StepResult, build_eval_manifest, load_eval_manifest
from .formats import DynamicSchemaSpec, OutputFormat, parse_prediction_to_annotation, render_target
from .json_schema_validator import validate_json_schema
from .rewards import RewardBreakdown, RewardEngine
from .rl_hygiene import (
    build_turn_loss_masks,
    compute_trajectory_hygiene,
    detect_repetition_loop,
    run_batch_rollouts_async,
    run_episode_async,
)
from .schema import FrameOCR, OCRAnnotation, Point, Text, TextLine, TextStyle, VideoOCRAnnotation, polygon_iou
from .tasks import NegativeLinePool, TaskGenerator, TaskSpec, TaskType
from .tools import TOOL_SCHEMAS, TOOL_SYSTEM_PROMPT, ToolCall, ToolCallRecord, ToolResult, VisualToolExecutor
from .transforms import ImageTransform, transform_annotation, transform_image, transform_image_size, transform_polygon

__all__ = [
    "CurriculumScheduler",
    "CurriculumState",
    "DynamicSchemaSpec",
    "FrameOCR",
    "ImageComplexityBreakdown",
    "ImageTransform",
    "MultiTurnOCREnv",
    "OCRAnnotation",
    "OCRDataset",
    "OCRSample",
    "Observation",
    "OutputFormat",
    "Point",
    "RewardBreakdown",
    "RewardEngine",
    "StepResult",
    "TOOL_SCHEMAS",
    "TOOL_SYSTEM_PROMPT",
    "TaskGenerator",
    "TaskSpec",
    "TaskType",
    "Text",
    "TextLine",
    "TextStyle",
    "ToolCall",
    "ToolCallRecord",
    "ToolResult",
    "VideoOCRAnnotation",
    "VisualToolExecutor",
    "assign_group_split",
    "build_eval_manifest",
    "build_turn_loss_masks",
    "compute_trajectory_hygiene",
    "detect_repetition_loop",
    "load_eval_manifest",
    "parse_prediction_to_annotation",
    "polygon_iou",
    "render_target",
    "run_batch_rollouts_async",
    "run_episode_async",
    "score_image_complexity",
    "transform_annotation",
    "transform_image",
    "transform_image_size",
    "transform_polygon",
    "validate_json_schema",
]
