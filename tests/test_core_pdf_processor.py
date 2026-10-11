"""Tests for PDF processor."""

import os
import pytest

from duizhang.core.errors import PDFExtractionError
from duizhang.core.pdf_processor import PDFProcessor


class TestPDFProcessor:

    def test_init(self, config):
        processor = PDFProcessor(config)
        assert processor is not None

    def test_extract_nonexistent_file(self, config):
        processor = PDFProcessor(config)
        with pytest.raises(PDFExtractionError):
            processor.extract_text("/nonexistent/file.pdf")

    def test_split_text_empty(self, config):
        processor = PDFProcessor(config)
        assert processor.split_text("") == []
        assert processor.split_text("   ") == []

    def test_split_text(self, config):
        processor = PDFProcessor(config)
        text = "This is a test. " * 100
        chunks = processor.split_text(text)
        assert len(chunks) > 0

    def test_clean_text(self, config):
        processor = PDFProcessor(config)
        text = "Hello\n\n\n   World\n\n  Test"
        cleaned = processor.clean_text(text)
        assert "\n\n\n" not in cleaned
        assert "  " not in cleaned
