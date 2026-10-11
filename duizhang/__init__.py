"""DuiZhang - LLM Chinese Couplet Generation Evaluation Framework."""

__version__ = "0.1.0"

from .api import ToolResult, evaluate_couplet, index_documents
from .core.errors import (
    DuiZhangError, ConfigurationError, ValidationError, APIError,
    DatabaseError, FileError, TimeoutError, ModelError,
)
from .core.constants import APP_NAME, APP_VERSION, DEFAULT_LANGUAGE

__all__ = [
    "__version__", "APP_NAME", "APP_VERSION", "DEFAULT_LANGUAGE",
    "ToolResult", "evaluate_couplet", "index_documents",
    "DuiZhangError", "ConfigurationError", "ValidationError", "APIError",
    "DatabaseError", "FileError", "TimeoutError", "ModelError",
]
