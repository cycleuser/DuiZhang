"""DuiZhang Core Module - Shared infrastructure for couplet evaluation and PDF processing."""

from .config import Config, CONFIG
from .constants import (
    APP_NAME, APP_VERSION, DEFAULT_LANGUAGE, DEFAULT_OLLAMA_URL,
    DEFAULT_CHAT_MODEL, DEFAULT_EMBED_MODEL, DEFAULT_CHUNK_SIZE,
    DEFAULT_CHUNK_OVERLAP, DEFAULT_RETRIEVER_K, DEFAULT_MAX_SAMPLES,
    DEFAULT_EVAL_SAMPLES, DEFAULT_GEN_TEMPERATURE, DEFAULT_EVAL_TEMPERATURE,
)
from .errors import (
    DuiZhangError, ConfigurationError, ValidationError, APIError,
    DatabaseError, FileError, TimeoutError, ModelError,
)
from .ollama_client import OllamaClient
from .pdf_processor import PDFProcessor
from .kb_builder import KnowledgeBaseBuilder
from .summarizer import Summarizer

__all__ = [
    "Config", "CONFIG",
    "APP_NAME", "APP_VERSION", "DEFAULT_LANGUAGE",
    "DEFAULT_OLLAMA_URL", "DEFAULT_CHAT_MODEL", "DEFAULT_EMBED_MODEL",
    "DEFAULT_CHUNK_SIZE", "DEFAULT_CHUNK_OVERLAP", "DEFAULT_RETRIEVER_K",
    "DEFAULT_MAX_SAMPLES", "DEFAULT_EVAL_SAMPLES",
    "DEFAULT_GEN_TEMPERATURE", "DEFAULT_EVAL_TEMPERATURE",
    "DuiZhangError", "ConfigurationError", "ValidationError", "APIError",
    "DatabaseError", "FileError", "TimeoutError", "ModelError",
    "OllamaClient", "PDFProcessor", "KnowledgeBaseBuilder", "Summarizer",
]
