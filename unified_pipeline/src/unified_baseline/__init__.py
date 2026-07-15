"""Unified baseline scaffold package."""

from .artifacts import ArtifactPaths
from .config import ResolvedConfig
from .run_context import RunContext
from .stage_runner import STAGE_ORDER, run_pipeline

__all__ = [
    "ArtifactPaths",
    "ResolvedConfig",
    "RunContext",
    "STAGE_ORDER",
    "run_pipeline",
]

__version__ = "0.1.0"
