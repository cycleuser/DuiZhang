"""Tests for core configuration."""

import json
import os

import pytest

from duizhang.core.config import Config, EvalConfig, OllamaConfig, PDFRAGConfig, PathConfig
from duizhang.core.constants import (
    DEFAULT_CHAT_MODEL, DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE,
    DEFAULT_EMBED_MODEL, DEFAULT_LANGUAGE, DEFAULT_OLLAMA_URL,
    DEFAULT_RETRIEVER_K,
)
from duizhang.core.errors import ConfigurationError


class TestConfig:

    def test_default_config(self):
        config = Config()
        assert isinstance(config.ollama, OllamaConfig)
        assert isinstance(config.pdf_rag, PDFRAGConfig)
        assert isinstance(config.evaluation, EvalConfig)
        assert isinstance(config.paths, PathConfig)

    def test_ollama_defaults(self):
        config = OllamaConfig()
        assert config.base_url == DEFAULT_OLLAMA_URL
        assert config.chat_model == DEFAULT_CHAT_MODEL
        assert config.embed_model == DEFAULT_EMBED_MODEL

    def test_pdf_rag_defaults(self):
        config = PDFRAGConfig()
        assert config.chunk_size == DEFAULT_CHUNK_SIZE
        assert config.chunk_overlap == DEFAULT_CHUNK_OVERLAP
        assert config.retriever_k == DEFAULT_RETRIEVER_K

    def test_eval_defaults(self):
        config = EvalConfig()
        assert config.max_samples == 1000
        assert config.eval_samples == 10
        assert config.gen_temperature == 0.7
        assert config.eval_temperature == 0.1

    def test_ensure_directories(self, config):
        config.ensure_directories()
        assert os.path.exists(config.paths.data_dir)
        assert os.path.exists(config.paths.kb_dir)
        assert os.path.exists(config.paths.summary_dir)
        assert os.path.exists(config.paths.couplet_dir)

    def test_config_save_load(self, config):
        config.save()
        assert os.path.exists(config.paths.config_file)
        loaded = Config.load(config.paths.config_file)
        assert loaded.ollama.chat_model == config.ollama.chat_model

    def test_config_load_missing(self, config):
        with pytest.raises(ConfigurationError):
            Config.load("/nonexistent/config.json")

    def test_path_config_data_dir(self, config):
        config.paths._data_dir = "/custom/data"
        assert config.paths.data_dir == "/custom/data"
        assert config.paths.kb_dir == "/custom/data/knowledge_bases"
