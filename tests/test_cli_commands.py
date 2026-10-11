"""Tests for CLI commands."""

import pytest

from duizhang.cli_app import cli_main
from duizhang.core.config import Config


class TestCLICommands:

    def test_no_command_shows_help(self, capsys):
        cli_main([])
        captured = capsys.readouterr()
        assert "usage" in captured.out.lower() or "help" in captured.out.lower()

    def test_models_command_no_ollama(self, config, capsys):
        cli_main(["models"], config=config)
        captured = capsys.readouterr()
        assert "No models found" in captured.out or "Failed to connect" in captured.out

    def test_eval_command_no_data(self, config, capsys):
        cli_main(["eval", "--model", "test", "--samples", "1"], config=config)
        captured = capsys.readouterr()
        assert "No valid couplet pairs" in captured.out

    def test_config_show(self, config, capsys):
        cli_main(["config", "show"], config=config)
        captured = capsys.readouterr()
        assert "Configuration" in captured.out

    def test_config_get_no_key(self, config, capsys):
        cli_main(["config", "get"], config=config)
        captured = capsys.readouterr()
        assert "key" in captured.out.lower()

    def test_config_set_no_args(self, config, capsys):
        cli_main(["config", "set"], config=config)
        captured = capsys.readouterr()
        assert "key" in captured.out.lower()

    def test_kb_list_empty(self, config, capsys):
        cli_main(["kb", "list"], config=config)
        captured = capsys.readouterr()
        assert "No knowledge bases" in captured.out or "Knowledge Bases" in captured.out

    def test_kb_search_no_query(self, config, capsys):
        cli_main(["kb", "search"], config=config)
        captured = capsys.readouterr()
        assert "query" in captured.out.lower()

    def test_pdf_no_pdfs(self, config, capsys):
        cli_main(["pdf"], config=config)
        captured = capsys.readouterr()
        assert "No PDF" in captured.out

    def test_run_no_ollama(self, config, capsys):
        cli_main(["run", "--model", "test", "--input", "春风送暖"], config=config)
        captured = capsys.readouterr()
        assert "failed" in captured.out.lower() or "Generation" in captured.out
