"""Ollama API client for chat and embedding operations."""

import os
import subprocess
from typing import Any, Dict, List, Optional

import ollama

from ..core.errors import APIError, ModelError, TimeoutError
from ..core.constants import DEFAULT_OLLAMA_URL


class OllamaClient:
    """Unified Ollama API client."""

    def __init__(self, base_url: str = DEFAULT_OLLAMA_URL):
        self.base_url = base_url
        self._client = ollama.Client(host=base_url)
        self._available_models: Optional[List[str]] = None

    def is_available(self) -> bool:
        try:
            self.list_models()
            return True
        except Exception:
            return False

    def list_models(self) -> List[str]:
        if self._available_models is not None:
            return self._available_models
        try:
            response = self._client.list()
            if isinstance(response, dict) and "models" in response:
                models = [m.get("name", m.get("model", str(m))) for m in response["models"]]
            elif isinstance(response, list):
                models = [m.get("name", m.get("model", str(m))) for m in response]
            else:
                models = []
            self._available_models = sorted(models) if models else []
            return self._available_models
        except Exception as e:
            raise APIError(f"Failed to list Ollama models: {e}")

    def get_model_info(self, model_name: str) -> Dict[str, Any]:
        try:
            cmd = ["ollama", "show", model_name]
            result = subprocess.run(cmd, capture_output=True, text=True, check=False)
            output = result.stdout

            parameters, context_length, embedding_length = 0, 0, 0
            model_section = ""
            if "Model" in output:
                import re
                model_match = re.search(r"Model(.*?)(?:Parameters|License|$)", output, re.DOTALL)
                if model_match:
                    model_section = model_match.group(1)

            import re
            param_match = re.search(r"parameters\s+(\d+(\.\d+)?[BbMmKk])", model_section)
            if param_match:
                parameters = float(param_match.group(1).replace("B", "").replace("M", "").replace("K", ""))
            ctx_match = re.search(r"context length\s+(\d+)", model_section)
            if ctx_match:
                context_length = int(ctx_match.group(1))
            emb_match = re.search(r"embedding length\s+(\d+)", model_section)
            if emb_match:
                embedding_length = int(emb_match.group(1))

            return {
                "parameters": parameters,
                "context_length": context_length,
                "embedding_length": embedding_length,
            }
        except Exception:
            return {"parameters": 0, "context_length": 0, "embedding_length": 0}

    def chat(
        self,
        model: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        stream: bool = False,
        max_retries: int = 3,
    ) -> Dict[str, Any]:
        for attempt in range(max_retries):
            try:
                response = self._client.chat(
                    model=model,
                    messages=messages,
                    options={"temperature": temperature},
                    stream=stream,
                )
                return response
            except Exception as e:
                if attempt < max_retries - 1:
                    continue
                raise APIError(f"Chat failed after {max_retries} retries: {e}")

    def embed(self, model: str, text: str) -> List[float]:
        try:
            response = self._client.embed(model=model, input=text)
            if isinstance(response, dict) and "embeddings" in response:
                return response["embeddings"][0]
            return []
        except Exception as e:
            raise APIError(f"Embedding failed: {e}")

    def generate(
        self,
        model: str,
        prompt: str,
        temperature: float = 0.3,
        max_retries: int = 3,
    ) -> str:
        for attempt in range(max_retries):
            try:
                response = self._client.chat(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    options={"temperature": temperature},
                    stream=False,
                )
                return response["message"]["content"]
            except Exception as e:
                if attempt < max_retries - 1:
                    continue
                raise APIError(f"Generate failed after {max_retries} retries: {e}")
