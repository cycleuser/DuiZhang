"""Report generation from document summaries."""

import os
import time
from typing import Dict

from langchain_community.llms import Ollama

import ollama as ollama_lib

from ..core.config import Config


INTRODUCTION_PROMPT = """
请根据以下要点生成一份研究报告的引言和文献综述前半部分:

1. 引言部分:
   - 介绍对联作为中国传统文化的重要组成部分，其教育意义和社会民俗文化意义
   - 说明为什么对联适合作为评估大语言模型语言能力的工具
   - 简要概述使用计算语言学评估对联能力来测试大语言模型语言能力的研究意义

2. 文献综述 (只写前半部分的总体概述):
   - 总体介绍现有研究对大语言模型在垂直领域场景化应用的见解
   - 概述不同研究中提出的评估方法
"""

FINAL_SECTIONS_PROMPT = """
根据以下{doc_count}篇文献的分析，生成研究报告的后续章节。确保引用每篇文献的相关内容，使用[文献名]的格式引用。

章节结构:
1. 计算语言学在对联评估中的应用
   - 分析如何使用计算语言学方法对对联质量进行定量评估
   - 说明这些方法在评估大语言模型生成的对联中的适用性

2. 提出的评估框架
   - 使用现有上下联作为基准数据
   - 让不同大语言模型生成下联
   - 与已有下联进行比较的方法
   - 定量评价指标体系

3. 结论与未来工作

文献分析摘要:
"""


class ReportGenerator:
    """Generates comprehensive research reports from document summaries."""

    def __init__(self, config: Config | None = None):
        self.config = config or Config()
        self._llm = Ollama(
            model=self.config.ollama.chat_model,
            temperature=self.config.ollama.chat_temperature,
            base_url=self.config.ollama.base_url,
        )

    def generate(self, summaries: Dict[str, str]) -> str:
        if not summaries:
            error_msg = "No document summaries available, cannot generate report."
            self._save_report(error_msg)
            return error_msg

        individual_analyses = self._generate_individual_analyses(summaries)
        introduction = self._generate_introduction()
        final_sections = self._generate_final_sections(summaries)

        report = self._assemble_report(introduction, individual_analyses, final_sections, summaries)
        self._save_report(report)
        return report

    def _generate_individual_analyses(self, summaries: Dict[str, str]) -> Dict[str, str]:
        analyses = {}
        for idx, (name, summary) in enumerate(summaries.items()):
            prompt = f"""
请对下面的文献摘要进行详细分析，生成一份独立的文献综述段落。
需要详细讨论该文献的具体内容、核心观点、研究方法、重要发现和对研究领域的贡献。
特别关注与"使用传统计算语言学评估对联能力来横评不同大语言模型的语言能力"相关的内容。

文献名称: {name}
文献摘要:
{summary}
"""
            try:
                analyses[name] = self._llm.invoke(prompt)
            except Exception:
                try:
                    response = ollama_lib.chat(
                        model=self.config.ollama.chat_model,
                        messages=[{"role": "user", "content": prompt}],
                        options={"temperature": 0.2},
                        stream=False,
                    )
                    analyses[name] = response["message"]["content"]
                except Exception:
                    analyses[name] = f"[Failed to analyze {name}]"
        return analyses

    def _generate_introduction(self) -> str:
        try:
            return self._llm.invoke(INTRODUCTION_PROMPT)
        except Exception:
            try:
                response = ollama_lib.chat(
                    model=self.config.ollama.chat_model,
                    messages=[{"role": "user", "content": INTRODUCTION_PROMPT}],
                    options={"temperature": 0.2},
                    stream=False,
                )
                return response["message"]["content"]
            except Exception:
                return "# 引言\n\n[Failed to generate introduction]\n\n# 文献综述\n\n"

    def _generate_final_sections(self, summaries: Dict[str, str]) -> str:
        prompt = FINAL_SECTIONS_PROMPT.format(doc_count=len(summaries))
        for idx, (name, summary) in enumerate(summaries.items()):
            short_summary = " ".join(summary.split()[:100]) + "..."
            prompt += f"\n文献{idx+1}: {name}\n{short_summary}\n"
        try:
            return self._llm.invoke(prompt)
        except Exception:
            return "## 计算语言学在对联评估中的应用\n\n[Failed]\n\n## 提出的评估框架\n\n[Failed]\n\n## 结论与未来工作\n\n[Failed]"

    def _assemble_report(self, introduction, analyses, final_sections, summaries) -> str:
        header = "# 使用传统计算语言学评估对联能力来横评不同大语言模型的语言能力 - 研究综述\n\n"
        header += f"**生成日期:** {time.strftime('%Y-%m-%d')}\n\n"
        header += "**参考文献:**\n\n"
        for idx, name in enumerate(summaries.keys()):
            header += f"{idx+1}. {name}\n"
        header += "\n---\n\n"

        literature_review = "## 文献综述\n\n以下是对各文献的详细分析：\n\n"
        for idx, (name, analysis) in enumerate(analyses.items()):
            literature_review += f"### {idx+1}. {name}\n\n{analysis}\n\n"

        return header + introduction + "\n\n" + literature_review + "\n\n" + final_sections

    def _save_report(self, report: str) -> None:
        with open(self.config.paths.final_report, "w", encoding="utf-8") as f:
            f.write(report)
