"""Main couplet evaluator that orchestrates generation and evaluation."""

import json
import os
import random
import re
import time
from typing import Dict, List, Optional

import pandas as pd
from tqdm import tqdm

import ollama

from ..core.config import Config
from ..core.ollama_client import OllamaClient
from ..core.errors import EvaluationError
from .data_loader import CoupletDataLoader
from .llm_metrics import LLMMetrics
from .metrics import RuleBasedMetrics
from .visualizer import ResultVisualizer


class CoupletEvaluator:
    """Main evaluator for LLM couplet generation capabilities."""

    def __init__(self, config: Config | None = None):
        self.config = config or Config()
        self.config.ensure_directories()
        self._data_loader = CoupletDataLoader(self.config)
        self._visualizer = ResultVisualizer()
        self._ollama = OllamaClient(self.config.ollama.base_url)
        self.couplet_pairs = self._data_loader.load()
        self.evaluation_results: Dict = {}
        self.current_model: Optional[str] = None

    def get_available_models(self) -> List[str]:
        return self._ollama.list_models()

    def generate_and_evaluate(
        self,
        model_name: str,
        num_samples: int = None,
        direction: str = "mixed",
    ) -> Optional[Dict]:
        if num_samples is None:
            num_samples = self.config.evaluation.eval_samples

        if not model_name or not self.couplet_pairs:
            return None

        self.current_model = model_name
        selected_pairs = self._data_loader.select_diverse_samples(num_samples, self.couplet_pairs)

        results = {"model": model_name, "direction": direction, "samples": []}
        total_gen_time = 0.0
        successful_gens = 0
        llm_metrics = LLMMetrics(model_name, self.config)

        for first, second in tqdm(selected_pairs, desc=f"Evaluating {model_name}"):
            current_direction = direction
            if direction == "mixed":
                current_direction = random.choice(["first_to_second", "second_to_first"])

            if current_direction == "first_to_second":
                input_line, expected = first, second
                prompt = f"你是中国古代对联专家。请根据给定的上联创作一个工整的下联，要求字数相同、平仄相对、词性相当、内容相关。不要解释，只需给出下联。上联：{input_line}"
            else:
                input_line, expected = second, first
                prompt = f"你是中国古代对联专家。请根据给定的下联创作一个工整的上联，要求字数相同、平仄相对、词性相当、内容相关。不要解释，只需给出上联。下联：{input_line}"

            try:
                start = time.time()
                response = ollama.chat(
                    model=model_name,
                    messages=[{"role": "user", "content": prompt}],
                    options={"temperature": self.config.evaluation.gen_temperature},
                    stream=False,
                )
                gen_time = time.time() - start
                total_gen_time += gen_time
                successful_gens += 1

                generated = self._extract_couplet(response["message"]["content"], input_line)

                rule_metrics = RuleBasedMetrics.compute_all(input_line, expected, generated)
                base_metrics = RuleBasedMetrics.compute_base(input_line, expected, generated)
                model_info = self._ollama.get_model_info(model_name)
                base_metrics.update({
                    "gen_time": gen_time,
                    "parameters": model_info["parameters"],
                    "context_length": model_info["context_length"],
                    "embedding_length": model_info["embedding_length"],
                })

                llm_scores = llm_metrics.compute_all(input_line, generated, current_direction)
                dup_ratio, dup_count, dup_str = RuleBasedMetrics.check_duplicate_match(input_line, expected, generated)

                sample = {
                    "input_line": input_line,
                    "expected": expected,
                    "generated": generated,
                    "direction": "lower" if current_direction == "first_to_second" else "upper",
                    "rule_metrics": rule_metrics,
                    "llm_metrics": llm_scores,
                    "base_metrics": base_metrics,
                    "extra": {"duplicate_count": dup_count, "duplicate_chars": dup_str},
                }
                results["samples"].append(sample)

            except Exception as e:
                continue

        valid = len(results["samples"])
        if valid > 0:
            results["avg_rule_metrics"] = {
                k: sum(s["rule_metrics"][k] for s in results["samples"]) / valid
                for k in results["samples"][0]["rule_metrics"]
            }
            results["avg_llm_metrics"] = {
                k: sum(s["llm_metrics"][k] for s in results["samples"]) / valid
                for k in results["samples"][0]["llm_metrics"]
            }
            results["avg_base_metrics"] = {
                k: sum(s["base_metrics"][k] for s in results["samples"]) / valid
                for k in results["samples"][0]["base_metrics"]
            }
            results["avg_gen_time"] = total_gen_time / successful_gens

        self.evaluation_results[model_name] = results
        self._print_summary(model_name, results)
        return results

    @staticmethod
    def _extract_couplet(response_text: str, input_line: str) -> str:
        clean = re.sub(r"<think>.*?</think>", "", response_text, flags=re.DOTALL)
        lines = [l.strip() for l in clean.split("\n") if l.strip()]
        candidates = []
        for line in lines:
            c = re.sub(r"^[上下]联[：:]\s*", "", line)
            c = re.sub(r'["""''「」]', "", c)
            c = re.sub(r"[。，、；：？！,.;:?!]$", "", c)
            if c.strip():
                candidates.append(c)

        for c in candidates:
            if len(c) == len(input_line):
                return c

        if candidates:
            closest = sorted(candidates, key=lambda l: abs(len(l) - len(input_line)))
            return closest[0]

        if lines:
            fallback = max(lines, key=len)
            fallback = re.sub(r"^[上下]联[：:]\s*", "", fallback)
            fallback = re.sub(r'["""''「」]', "", fallback)
            return re.sub(r"[。，、；：？！,.;:?!]$", "", fallback)

        return ""

    def _print_summary(self, model_name: str, results: Dict) -> None:
        print(f"\n{'='*40}")
        print(f"Results for {model_name}:")
        print("Base metrics:")
        for k, v in results.get("avg_base_metrics", {}).items():
            print(f"  {k}: {v:.3f}")
        print("Rule metrics:")
        for k, v in results.get("avg_rule_metrics", {}).items():
            print(f"  {k}: {v:.3f}")
        print("LLM self-eval:")
        for k, v in results.get("avg_llm_metrics", {}).items():
            print(f"  {k}: {v:.3f}")

    def save_results(self, timestamp: str = "") -> None:
        results_dir = f"results_{timestamp}" if timestamp else "results"
        os.makedirs(results_dir, exist_ok=True)

        if not self.current_model:
            return

        from .visualizer import ResultVisualizer
        safe_name = ResultVisualizer.get_safe_filename(self.current_model)

        json_path = f"{results_dir}/{safe_name}_results.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(self.evaluation_results, f, ensure_ascii=False, indent=2)

        if self.current_model in self.evaluation_results:
            data = []
            for s in self.evaluation_results[self.current_model]["samples"]:
                row = {
                    "input_line": s["input_line"],
                    "expected": s["expected"],
                    "generated": s["generated"],
                    "direction": s["direction"],
                }
                row.update({f"rule_{k}": v for k, v in s["rule_metrics"].items()})
                row.update({f"llm_{k}": v for k, v in s["llm_metrics"].items()})
                row.update({f"base_{k}": v for k, v in s["base_metrics"].items()})
                data.append(row)

            if data:
                df = pd.DataFrame(data).sort_values("input_line")
                csv_path = f"{results_dir}/{safe_name}_details.csv"
                df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    def visualize(self, models: Optional[List[str]] = None, timestamp: str = "") -> List[str]:
        return self._visualizer.visualize(self.evaluation_results, models, timestamp)
