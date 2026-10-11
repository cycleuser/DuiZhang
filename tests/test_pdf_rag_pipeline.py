"""Tests for PDF RAG pipeline."""

import os

from duizhang.pdf_rag.pipeline import PDFRAGPipeline


class TestPDFRAGPipeline:

    def test_init(self, config):
        pipeline = PDFRAGPipeline(config)
        assert pipeline is not None

    def test_run_no_pdfs(self, config, capsys):
        pipeline = PDFRAGPipeline(config)
        pipeline.run()
        captured = capsys.readouterr()
        assert "No PDF files found" in captured.out

    def test_get_base_name(self):
        name = PDFRAGPipeline._get_base_name("/path/to/test_document.pdf")
        assert name == "test_document"

    def test_get_base_name_chinese(self):
        name = PDFRAGPipeline._get_base_name("/path/to/测试文档.pdf")
        assert name == "测试文档"
