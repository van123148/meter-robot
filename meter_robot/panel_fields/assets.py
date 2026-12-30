"""Resolve optional panel models per reader, independently of the working directory."""

from contextvars import ContextVar
from pathlib import Path

model_directory = ContextVar(
    "model_directory", default=Path(__file__).resolve().parents[2] / "models"
)
