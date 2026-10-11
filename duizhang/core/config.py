"""Configuration management for DuiZhang."""

import json
import os
from dataclasses import asdict, dataclass, field
from typing import Optional

from .constants import (
    APP_NAME, DEFAULT_CHAT_MODEL, DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE,
    DEFAULT_EMBED_MODEL, DEFAULT_EVAL_SAMPLES, DEFAULT_EVAL_TEMPERATURE,
    DEFAULT_GEN_TEMPERATURE, DEFAULT_LANGUAGE, DEFAULT_MAX_PATH_LENGTH,
    DEFAULT_MAX_RETRIES, DEFAULT_MAX_SAMPLES, DEFAULT_OLLAMA_URL,
    DEFAULT_REQUEST_DELAY, DEFAULT_RETRIEVER_K,
)
from .errors import ConfigurationError


@dataclass
class OllamaConfig:
    """Ollama model configuration."""
    base_url: str = DEFAULT_OLLAMA_URL
    chat_model: str = DEFAULT_CHAT_MODEL
    embed_model: str = DEFAULT_EMBED_MODEL
    chat_temperature: float = DEFAULT_GEN_TEMPERATURE
    eval_temperature: float = DEFAULT_EVAL_TEMPERATURE


@dataclass
class PDFRAGConfig:
    """PDF RAG pipeline configuration."""
    chunk_size: int = DEFAULT_CHUNK_SIZE
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP
    retriever_k: int = DEFAULT_RETRIEVER_K
    max_path_length: int = DEFAULT_MAX_PATH_LENGTH
    request_delay: float = DEFAULT_REQUEST_DELAY


@dataclass
class EvalConfig:
    """Couplet evaluation configuration."""
    max_samples: int = DEFAULT_MAX_SAMPLES
    eval_samples: int = DEFAULT_EVAL_SAMPLES
    gen_temperature: float = DEFAULT_GEN_TEMPERATURE
    eval_temperature: float = DEFAULT_EVAL_TEMPERATURE
    max_retries: int = DEFAULT_MAX_RETRIES
    reasonable_length_min: int = 4
    reasonable_length_max: int = 20
    default_score_on_failure: float = 0.5


@dataclass
class PathConfig:
    """Directory path configuration."""
    base_dir: str = field(default_factory=lambda: os.getcwd())
    _data_dir: Optional[str] = None

    @property
    def data_dir(self) -> str:
        if self._data_dir:
            return self._data_dir
        return os.path.join(self.base_dir, "data")

    @property
    def kb_dir(self) -> str:
        return os.path.join(self.data_dir, "knowledge_bases")

    @property
    def summary_dir(self) -> str:
        return os.path.join(self.data_dir, "summaries")

    @property
    def couplet_dir(self) -> str:
        return os.path.join(self.data_dir, "couplet")

    @property
    def log_file(self) -> str:
        return os.path.join(self.data_dir, "process_log.txt")

    @property
    def failed_files_log(self) -> str:
        return os.path.join(self.data_dir, "failed_files.txt")

    @property
    def final_report(self) -> str:
        return os.path.join(self.data_dir, "final_report.md")

    @property
    def in_txt(self) -> str:
        return os.path.join(self.couplet_dir, "in.txt")

    @property
    def out_txt(self) -> str:
        return os.path.join(self.couplet_dir, "out.txt")

    @property
    def config_file(self) -> str:
        return os.path.join(self.data_dir, "duizhang_config.json")


@dataclass
class Config:
    """Main configuration container."""
    ollama: OllamaConfig = field(default_factory=OllamaConfig)
    pdf_rag: PDFRAGConfig = field(default_factory=PDFRAGConfig)
    evaluation: EvalConfig = field(default_factory=EvalConfig)
    paths: PathConfig = field(default_factory=PathConfig)
    language: str = DEFAULT_LANGUAGE

    def ensure_directories(self) -> None:
        for dir_path in [
            self.paths.data_dir, self.paths.kb_dir,
            self.paths.summary_dir, self.paths.couplet_dir,
        ]:
            os.makedirs(dir_path, exist_ok=True)

    def save(self, path: str = None) -> None:
        path = path or self.paths.config_file
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str) -> "Config":
        if not os.path.exists(path):
            raise ConfigurationError(f"Config file not found: {path}")
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        config = cls()
        if "ollama" in data:
            config.ollama = OllamaConfig(**data["ollama"])
        if "pdf_rag" in data:
            config.pdf_rag = PDFRAGConfig(**data["pdf_rag"])
        if "evaluation" in data:
            config.evaluation = EvalConfig(**data["evaluation"])
        if "paths" in data:
            config.paths = PathConfig(**data["paths"])
        if "language" in data:
            config.language = data["language"]
        return config


CONFIG = Config()
