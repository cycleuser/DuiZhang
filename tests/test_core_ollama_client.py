"""Tests for Ollama client."""

import os
from unittest.mock import patch, MagicMock

import pytest

from duizhang.core.errors import APIError
from duizhang.core.ollama_client import OllamaClient


class TestOllamaClient:

    def test_init(self):
        client = OllamaClient()
        assert client.base_url == "http://localhost:11434"

    def test_init_custom_url(self):
        client = OllamaClient("http://custom:11434")
        assert client.base_url == "http://custom:11434"

    def test_is_available_false(self):
        with patch("ollama.Client") as mock_client:
            mock_client.return_value.list.side_effect = Exception("Connection refused")
            client = OllamaClient("http://nonexistent:99999")
            assert client.is_available() is False

    def test_list_models_no_connection(self):
        with patch("ollama.Client") as mock_client:
            mock_client.return_value.list.side_effect = Exception("Connection refused")
            client = OllamaClient("http://nonexistent:99999")
            with pytest.raises(APIError):
                client.list_models()

    def test_get_model_info_no_connection(self):
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(stdout="", returncode=1)
            client = OllamaClient()
            info = client.get_model_info("nonexistent")
            assert info == {"parameters": 0, "context_length": 0, "embedding_length": 0}

    def test_chat_no_connection(self):
        with patch("ollama.Client") as mock_client:
            mock_client.return_value.chat.side_effect = Exception("Connection refused")
            client = OllamaClient("http://nonexistent:99999")
            with pytest.raises(APIError):
                client.chat("test", [{"role": "user", "content": "hi"}], max_retries=1)

    def test_embed_no_connection(self):
        with patch("ollama.Client") as mock_client:
            mock_client.return_value.embed.side_effect = Exception("Connection refused")
            client = OllamaClient("http://nonexistent:99999")
            with pytest.raises(APIError):
                client.embed("test", "hello")

    def test_generate_no_connection(self):
        with patch("ollama.Client") as mock_client:
            mock_client.return_value.chat.side_effect = Exception("Connection refused")
            client = OllamaClient("http://nonexistent:99999")
            with pytest.raises(APIError):
                client.generate("test", "hello", max_retries=1)

    def test_list_models_success(self):
        with patch("ollama.Client") as mock_client:
            mock_client.return_value.list.return_value = {
                "models": [{"name": "qwen2.5:7b"}, {"name": "llama3:8b"}]
            }
            client = OllamaClient()
            models = client.list_models()
            assert "qwen2.5:7b" in models
            assert "llama3:8b" in models

    def test_chat_success(self):
        with patch("ollama.Client") as mock_client:
            mock_client.return_value.chat.return_value = {
                "message": {"content": "Generated couplet"}
            }
            client = OllamaClient()
            result = client.chat("test", [{"role": "user", "content": "hi"}])
            assert result["message"]["content"] == "Generated couplet"
