"""Tests for knowledge base builder."""

import os
import pytest

from duizhang.core.kb_builder import KnowledgeBaseBuilder


class TestKnowledgeBaseBuilder:

    def test_init(self, config):
        builder = KnowledgeBaseBuilder(config)
        assert builder is not None
        assert os.path.exists(config.paths.kb_dir)

    def test_create_safe_filename(self):
        name = KnowledgeBaseBuilder._create_safe_filename("test.pdf")
        assert len(name) == 8
        assert all(c in "0123456789abcdef" for c in name)

    def test_create_safe_filename_consistency(self):
        name1 = KnowledgeBaseBuilder._create_safe_filename("test.pdf")
        name2 = KnowledgeBaseBuilder._create_safe_filename("test.pdf")
        assert name1 == name2

    def test_load_empty_mapping(self, config):
        builder = KnowledgeBaseBuilder(config)
        assert builder._filename_mapping == {}

    def test_save_and_load_mapping(self, config):
        builder = KnowledgeBaseBuilder(config)
        builder._filename_mapping["abc12345"] = "test.pdf"
        builder._save_mapping()

        builder2 = KnowledgeBaseBuilder(config)
        assert "abc12345" in builder2._filename_mapping
        assert builder2._filename_mapping["abc12345"] == "test.pdf"

    def test_load_existing_no_kb(self, config):
        builder = KnowledgeBaseBuilder(config)
        result = builder.load_existing("/some/path/test.pdf")
        assert result is None
