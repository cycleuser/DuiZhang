"""Tests for unified API, tools, and package exports."""

import pytest

import duizhang
from duizhang.api import ToolResult, evaluate_couplet, index_documents
from duizhang.tools import TOOLS, dispatch


class TestPackageExports:

    def test_version(self):
        assert duizhang.__version__ == "0.1.0"

    def test_all_exports(self):
        expected = [
            "__version__", "APP_NAME", "APP_VERSION", "DEFAULT_LANGUAGE",
            "ToolResult", "evaluate_couplet", "index_documents",
            "DuiZhangError", "ConfigurationError", "ValidationError", "APIError",
            "DatabaseError", "FileError", "TimeoutError", "ModelError",
        ]
        for name in expected:
            assert hasattr(duizhang, name)


class TestToolResult:

    def test_success(self):
        result = ToolResult(success=True, data={"key": "value"})
        assert result.success is True
        assert result.data == {"key": "value"}
        assert result.error is None

    def test_failure(self):
        result = ToolResult(success=False, error="Something went wrong")
        assert result.success is False
        assert result.error == "Something went wrong"

    def test_to_dict(self):
        result = ToolResult(success=True, data=42, metrics={"score": 0.9})
        d = result.to_dict()
        assert d["success"] is True
        assert d["data"] == 42
        assert d["metrics"] == {"score": 0.9}


class TestEvaluateCouplet:

    def test_evaluate_basic(self):
        result = evaluate_couplet("春风送暖", "冬雪飘香", "秋月寒江")
        assert result.success is True
        assert result.metrics is not None
        assert "pos_match" in result.metrics

    def test_evaluate_empty(self):
        result = evaluate_couplet("春风送暖", "冬雪飘香", "")
        assert result.success is True
        assert result.metrics["length_match"] == 0.0


class TestTools:

    def test_tools_schema(self):
        assert len(TOOLS) == 3
        tool_names = [t["function"]["name"] for t in TOOLS]
        assert "evaluate_couplet" in tool_names
        assert "list_models" in tool_names
        assert "generate_couplet" in tool_names

    def test_dispatch_evaluate_couplet(self):
        result = dispatch("evaluate_couplet", {
            "input_line": "春风送暖",
            "expected": "冬雪飘香",
            "generated": "秋月寒江",
        })
        assert result["success"] is True
        assert "metrics" in result

    def test_dispatch_unknown_tool(self):
        result = dispatch("nonexistent", {})
        assert result["success"] is False
        assert "error" in result
