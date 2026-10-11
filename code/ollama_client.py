# -*- coding: utf-8 -*-
"""Ollama API client for couplet generation."""

import time
from typing import Tuple, Optional, Dict, Any
import ollama


class OllamaClient:
    def __init__(self, base_url: str = "http://localhost:11434"):
        self.base_url = base_url
        self.client = ollama.Client(host=base_url)

    def check_connection(self) -> bool:
        try:
            self.client.list()
            return True
        except Exception as e:
            print(f"Connection error: {e}")
            return False

    def list_models(self) -> list:
        try:
            models = self.client.list()
            return models.get('models', [])
        except Exception as e:
            print(f"Error listing models: {e}")
            return []

    def generate(
        self,
        model: str,
        prompt: str,
        think: bool = True,
        temperature: float = 0.7,
        max_tokens: int = 100,
    ) -> Tuple[str, float]:
        options = {
            'temperature': temperature,
            'num_predict': max_tokens,
        }

        start_time = time.time()
        try:
            response = self.client.chat(
                model=model,
                messages=[{'role': 'user', 'content': prompt}],
                options=options,
            )
            latency = time.time() - start_time
            message = response['message']

            thinking_content = getattr(message, 'thinking', None) or ""
            text = message.content or ""

            if thinking_content and not text:
                full_response = thinking_content
            elif text:
                full_response = text
            else:
                full_response = ""

            if not think:
                import re
                full_response = re.sub(r'<think>.*?</think>', '', full_response, flags=re.DOTALL).strip()

            return full_response, latency
        except Exception as e:
            print(f"Generation error: {e}")
            return "", time.time() - start_time

    def evaluate_with_llm(
        self,
        model: str,
        input_line: str,
        generated: str,
        reference: str,
        judge_model: str = "huihui_ai/qwen3.5-abliterated:0.8B",
    ) -> Dict[str, float]:
        eval_prompt = f"""请评价以下对联的质量，只返回0-1之间的分数：

上联：{input_line}
下联（生成）：{generated}
参考下联：{reference}

评分维度：
1. 词性对应(0-1)
2. 平仄协调(0-1)
3. 意境相符(0-1)
4. 整体质量(0-1)

请用以下JSON格式返回：
{{"pos_match":0.0,"tone_match":0.0,"imagery":0.0,"overall":0.0}}"""

        try:
            response = self.client.chat(
                model=judge_model,
                messages=[{'role': 'user', 'content': eval_prompt}],
                options={'temperature': 0.1, 'num_predict': 200},
            )
            text = response['message']['content'].strip()
            if '{' in text:
                text = text[text.find('{'):text.rfind('}')+1]
            import json
            scores = json.loads(text)
            return scores
        except Exception as e:
            print(f"Evaluation error: {e}")
            return {'pos_match': 0.5, 'tone_match': 0.5, 'imagery': 0.5, 'overall': 0.5}


if __name__ == "__main__":
    client = OllamaClient()
    print(f"Connection: {'OK' if client.check_connection() else 'FAILED'}")
    models = client.list_models()
    print(f"Available models: {len(models)}")
    for m in models[:5]:
        print(f"  - {m.get('name', 'unknown')}")