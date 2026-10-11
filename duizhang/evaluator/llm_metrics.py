"""LLM-based self-evaluation metrics for couplets."""

import re
from typing import Dict

import ollama

from ..core.config import Config
from ..core.constants import LLM_EVAL_DIMENSIONS


class LLMMetrics:
    """LLM-based self-evaluation for couplet quality."""

    PROMPTS = {
        "pos_match": "作为对联专家，请评价以下对联两句在词性对应上的匹配程度，最低为0分，满分为1分，只返回分数：\n上联：{upper}\n下联：{lower}\n请只返回0-1之间的分数，不要解释。",
        "structure_match": "作为对联专家，请评价以下对联两句在结构上的对应关系，最低为0分，满分为1分，只返回分数：\n上联：{upper}\n下联：{lower}\n请只返回0-1之间的分数，不要解释。",
        "rhythm_match": "作为对联专家，请评价以下对联两句在韵律和谐上的匹配程度，最低为0分，满分为1分，只返回分数：\n上联：{upper}\n下联：{lower}\n请只返回0-1之间的分数，不要解释。",
        "tone_match": "作为对联专家，请评价以下对联两句在平仄对应上的匹配程度，最低为0分，满分为1分，只返回分数：\n上联：{upper}\n下联：{lower}\n请只返回0-1之间的分数，不要解释。",
        "content_relevance": "作为对联专家，请评价以下对联两句在内容相关性上的对应关系如何，最低为0分，满分为1分，只返回分数：\n上联：{upper}\n下联：{lower}\n请只返回0-1之间的分数，不要解释。",
        "imagery_correspondence": "作为对联专家，请评价以下对联两句在意象上的对应关系如何，最低为0分，满分为1分，只返回分数：\n上联：{upper}\n下联：{lower}\n请只返回0-1之间的分数，不要解释。",
    }

    def __init__(self, model_name: str, config: Config | None = None):
        self.model_name = model_name
        self.config = config or Config()

    def _ask_llm(self, prompt: str) -> float:
        for attempt in range(self.config.evaluation.max_retries):
            try:
                response = ollama.chat(
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                    options={"temperature": self.config.evaluation.eval_temperature},
                    stream=False,
                )
                text = response["message"]["content"].strip()
                score_match = re.search(r"(\d+(\.\d+)?)", text)
                if score_match:
                    score = float(score_match.group(1))
                    return min(max(score / 10.0, 0.0), 1.0)
                return self.config.evaluation.default_score_on_failure
            except Exception:
                if attempt < self.config.evaluation.max_retries - 1:
                    continue
                return self.config.evaluation.default_score_on_failure

    def evaluate(self, dimension: str, input_line: str, generated: str, direction: str) -> float:
        upper = input_line if direction == "first_to_second" else generated
        lower = generated if direction == "first_to_second" else input_line
        prompt_template = self.PROMPTS.get(dimension)
        if not prompt_template:
            return self.config.evaluation.default_score_on_failure
        prompt = prompt_template.format(upper=upper, lower=lower)
        return self._ask_llm(prompt)

    def compute_all(self, input_line: str, generated: str, direction: str) -> Dict[str, float]:
        results = {}
        for dim in LLM_EVAL_DIMENSIONS:
            results[f"{dim}_llm"] = self.evaluate(dim, input_line, generated, direction)
        return results
