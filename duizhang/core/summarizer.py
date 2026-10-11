"""Document summarization using Ollama LLM."""

import hashlib
import json
import os
import glob
from typing import Dict

import ollama as ollama_lib

from ..core.config import Config


SUMMARY_PROMPT = """
你是一位学术研究助手，正在分析一篇学术论文。请根据提供的论文内容，生成一份全面的总结报告。

特别关注以下方面：
1. 总结文章的基本内容和主要观点
2. 分析文章如何与"使用传统计算语言学评估对联能力来横评不同大语言模型的语言能力"这一研究方向相关

重点关注：
- 对联作为传统文化的教育意义和社会民俗文化意义
- 对联的特殊结构和语义特点，为何它比一般自然语言更适合评估纯粹的语言能力
- 计算语言学方法如何用于评估对联的质量
- 大语言模型在垂直领域场景化应用的必要性和可行性
- 如何利用对联作为评估大语言模型语言能力的任务
- 大语言模型生成对联下联的能力如何反映其整体语言能力
- 对联评估的定量指标和方法

请直接引用论文中的关键内容和观点来支持你的总结。

分析的论文: {document_name}
"""


class Summarizer:
    """Generates summaries of documents using Ollama."""

    def __init__(self, config: Config | None = None):
        self.config = config or Config()

    def generate(
        self,
        vectordb=None,
        document_name: str = "",
        force_regenerate: bool = False,
    ) -> str:
        safe_name = self._create_safe_filename(document_name)
        summary_path = os.path.join(self.config.paths.summary_dir, f"{safe_name}_summary.txt")

        if os.path.exists(summary_path) and not force_regenerate:
            with open(summary_path, "r", encoding="utf-8") as f:
                return f.read()

        summary = self._generate_direct(document_name)
        self._save_summary(summary_path, summary)
        return summary

    def _generate_direct(self, document_name: str) -> str:
        prompt = SUMMARY_PROMPT.format(document_name=document_name)
        response = ollama_lib.chat(
            model=self.config.ollama.chat_model,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": self.config.ollama.chat_temperature},
            stream=False,
        )
        return response["message"]["content"]

    @staticmethod
    def _create_safe_filename(text: str) -> str:
        return hashlib.md5(text.encode()).hexdigest()[:8]

    def _save_summary(self, path: str, summary: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(summary)

    def load_existing_summaries(self) -> Dict[str, str]:
        summaries = {}
        mapping_file = os.path.join(self.config.paths.kb_dir, "filename_mapping.json")
        if not os.path.exists(mapping_file):
            return summaries

        try:
            with open(mapping_file, "r", encoding="utf-8") as f:
                mapping = json.load(f)
        except Exception:
            return summaries

        for summary_file in glob.glob(os.path.join(self.config.paths.summary_dir, "*_summary.txt")):
            try:
                basename = os.path.basename(summary_file)
                safe_name = basename.replace("_summary.txt", "")
                for file_safe_name, doc_name in mapping.items():
                    if safe_name == self._create_safe_filename(file_safe_name):
                        with open(summary_file, "r", encoding="utf-8") as f:
                            summaries[doc_name] = f.read()
                        break
            except Exception:
                pass

        return summaries
