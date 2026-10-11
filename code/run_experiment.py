# -*- coding: utf-8 -*-
"""Main experiment runner for couplet generation evaluation."""

import os
import sys
import json
import time
import argparse
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent))

from constants import (
    DEFAULT_OLLAMA_URL,
    DEFAULT_CHAT_MODEL,
    DEFAULT_EMBED_MODEL,
    DEFAULT_EVAL_SAMPLES,
    DEFAULT_GEN_TEMPERATURE,
    RESULTS_DIR,
    COUPLET_DATA_DIR,
)
from data_loader import CoupletDataLoader, CoupletSample
from ollama_client import OllamaClient
from metrics import compute_all_metrics


@dataclass
class GenerationResult:
    model: str
    thinking_mode: bool
    input_line: str
    generated_line: str
    reference_line: str
    latency_seconds: float
    metrics: Dict[str, float] = field(default_factory=dict)
    llm_scores: Dict[str, float] = field(default_factory=dict)


@dataclass
class ExperimentReport:
    model: str
    thinking_mode: bool
    num_samples: int
    avg_latency: float
    total_time: float
    metrics_summary: Dict[str, float]
    llm_scores_summary: Dict[str, float]
    individual_results: List[Dict]


def build_generation_prompt(input_line: str, think: bool = False) -> str:
    if think:
        return f"""请根据上联，对出下联。要求：
1. 词性对应、平仄协调
2. 意境相符、语义相关
3. 字数与上联相同

上联：{input_line}
下联："""
    else:
        return f"""作为对联专家，请为以下上联对出下联。要求：
1. 词性对应
2. 平仄协调
3. 意境相符
4. 字数相同

上联：{input_line}
下联："""


class ExperimentRunner:
    def __init__(
        self,
        models: List[str],
        data_dir: Optional[str] = None,
        output_dir: str = RESULTS_DIR,
    ):
        self.models = models
        self.data_loader = CoupletDataLoader(data_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.ollama_client = OllamaClient()

    def run_single_experiment(
        self,
        model: str,
        think_mode: bool,
        num_samples: int = DEFAULT_EVAL_SAMPLES,
        use_llm_judge: bool = False,
    ) -> ExperimentReport:
        samples = self.data_loader.load_samples(num_samples)
        results = []
        latencies = []
        total_start = time.time()

        print(f"\n{'='*60}")
        print(f"Model: {model}")
        print(f"Thinking Mode: {'ON' if think_mode else 'OFF'}")
        print(f"Samples: {len(samples)}")
        print(f"{'='*60}")

        for i, sample in enumerate(samples):
            prompt = build_generation_prompt(sample.first_line, think=think_mode)
            generated, latency = self.ollama_client.generate(
                model,
                prompt,
                think=think_mode,
                temperature=DEFAULT_GEN_TEMPERATURE,
            )
            latencies.append(latency)

            generated_clean = generated.strip() if generated else ""
            metrics = compute_all_metrics(
                sample.first_line,
                sample.second_line,
                generated_clean
            )

            llm_scores = {}
            if use_llm_judge:
                llm_scores = self.ollama_client.evaluate_with_llm(
                    model,
                    sample.first_line,
                    generated_clean,
                    sample.second_line,
                )

            result = GenerationResult(
                model=model,
                thinking_mode=think_mode,
                input_line=sample.first_line,
                generated_line=generated_clean,
                reference_line=sample.second_line,
                latency_seconds=latency,
                metrics=metrics,
                llm_scores=llm_scores,
            )
            results.append(result)

            if (i + 1) % 10 == 0:
                print(f"  Progress: {i+1}/{len(samples)} completed")

            time.sleep(0.3)

        total_time = time.time() - total_start
        avg_latency = sum(latencies) / len(latencies) if latencies else 0

        metrics_summary = self._compute_metrics_summary(results)
        llm_scores_summary = self._compute_llm_scores_summary(results)

        report = ExperimentReport(
            model=model,
            thinking_mode=think_mode,
            num_samples=len(results),
            avg_latency=avg_latency,
            total_time=total_time,
            metrics_summary=metrics_summary,
            llm_scores_summary=llm_scores_summary,
            individual_results=[asdict(r) for r in results],
        )

        self._save_report(report)
        return report

    def _compute_metrics_summary(self, results: List[GenerationResult]) -> Dict[str, float]:
        if not results:
            return {}

        keys = ['length_match', 'no_duplicate', 'pos_match', 'structure_match', 'tone_match', 'content_relevance']
        summary = {}
        for key in keys:
            values = [r.metrics.get(key, 0) for r in results]
            summary[f'avg_{key}'] = sum(values) / len(values) if values else 0

        summary['valid_rate'] = sum(1 for r in results if r.generated_line) / len(results)
        return summary

    def _compute_llm_scores_summary(self, results: List[GenerationResult]) -> Dict[str, float]:
        if not results or not results[0].llm_scores:
            return {}

        keys = ['pos_match', 'tone_match', 'imagery', 'overall']
        summary = {}
        for key in keys:
            values = [r.llm_scores.get(key, 0) for r in results if r.llm_scores]
            summary[f'avg_{key}'] = sum(values) / len(values) if values else 0
        return summary

    def _save_report(self, report: ExperimentReport):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_name = report.model.replace('/', '_')
        think_str = "think_ON" if report.thinking_mode else "think_OFF"
        filename = f"{model_name}_{think_str}_{timestamp}.json"
        filepath = self.output_dir / filename

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(asdict(report), f, ensure_ascii=False, indent=2)

        print(f"\nReport saved: {filepath}")
        print(f"  Avg Latency: {report.avg_latency:.3f}s")
        print(f"  Valid Rate: {report.metrics_summary.get('valid_rate', 0):.1%}")

    def run_full_experiment(
        self,
        num_samples: int = DEFAULT_EVAL_SAMPLES,
        use_llm_judge: bool = False,
    ) -> Dict[str, ExperimentReport]:
        all_reports = {}

        for model in self.models:
            for think_mode in [True, False]:
                key = f"{model}_think={think_mode}"
                try:
                    report = self.run_single_experiment(
                        model, think_mode, num_samples, use_llm_judge
                    )
                    all_reports[key] = report
                except Exception as e:
                    print(f"Error running {key}: {e}")
                    import traceback
                    traceback.print_exc()

        self._generate_comparison(all_reports)
        return all_reports

    def _generate_comparison(self, all_reports: Dict[str, ExperimentReport]):
        comparison = {
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'models': self.models,
            'comparisons': {}
        }

        for model in self.models:
            think_key = f"{model}_think=True"
            no_think_key = f"{model}_think=False"

            if think_key in all_reports and no_think_key in all_reports:
                think_r = all_reports[think_key]
                no_think_r = all_reports[no_think_key]

                m = model.replace('/', '_')
                comparison['comparisons'][m] = {
                    'model': model,
                    'think_ON': {
                        'avg_latency': think_r.avg_latency,
                        'metrics': think_r.metrics_summary,
                        'llm_scores': think_r.llm_scores_summary,
                    },
                    'think_OFF': {
                        'avg_latency': no_think_r.avg_latency,
                        'metrics': no_think_r.metrics_summary,
                        'llm_scores': no_think_r.llm_scores_summary,
                    },
                    'improvement': {
                        'latency_delta': think_r.avg_latency - no_think_r.avg_latency,
                        'latency_ratio': f"+{(think_r.avg_latency / no_think_r.avg_latency - 1) * 100:.1f}%" if no_think_r.avg_latency > 0 else "N/A",
                    }
                }

                for key in think_r.metrics_summary:
                    if key.startswith('avg_') and key in no_think_r.metrics_summary:
                        old_val = no_think_r.metrics_summary[key]
                        new_val = think_r.metrics_summary[key]
                        if old_val > 0:
                            pct = (new_val - old_val) / old_val * 100
                            comparison['comparisons'][m]['improvement'][key] = f"{pct:+.1f}%"
                        else:
                            comparison['comparisons'][m]['improvement'][key] = f"{new_val:.3f}"

        comparison_file = self.output_dir / "comparison_summary.json"
        with open(comparison_file, 'w', encoding='utf-8') as f:
            json.dump(comparison, f, ensure_ascii=False, indent=2)

        print(f"\n{'='*60}")
        print("COMPARISON SUMMARY")
        print(f"{'='*60}")

        for m, data in comparison['comparisons'].items():
            print(f"\nModel: {data['model']}")
            print(f"  Latency: OFF={data['think_OFF']['avg_latency']:.2f}s -> ON={data['think_ON']['avg_latency']:.2f}s ({data['improvement']['latency_ratio']})")
            for key, val in data['improvement'].items():
                if key not in ['latency_delta', 'latency_ratio']:
                    print(f"  {key}: {val}")

        print(f"\nComparison saved: {comparison_file}")


def parse_args():
    parser = argparse.ArgumentParser(description="Chinese Couplet Generation Evaluation")
    parser.add_argument(
        '--models',
        nargs='+',
        default=[DEFAULT_CHAT_MODEL, DEFAULT_EMBED_MODEL],
        help='Models to test',
    )
    parser.add_argument(
        '--samples',
        type=int,
        default=DEFAULT_EVAL_SAMPLES,
        help=f'Number of samples (default: {DEFAULT_EVAL_SAMPLES})',
    )
    parser.add_argument(
        '--data-dir',
        type=str,
        default=None,
        help='Directory containing couplet data',
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default=RESULTS_DIR,
        help='Output directory for results',
    )
    parser.add_argument(
        '--llm-judge',
        action='store_true',
        help='Use LLM for evaluation',
    )
    return parser.parse_args()


def main():
    args = parse_args()

    print("="*70)
    print("Chinese Couplet Generation - Thinking Mode Evaluation")
    print("="*70)
    print(f"Models: {args.models}")
    print(f"Samples: {args.samples}")
    print(f"Output: {args.output_dir}")
    print(f"LLM Judge: {args.llm_judge}")
    print("="*70)

    runner = ExperimentRunner(
        models=args.models,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
    )

    if not runner.ollama_client.check_connection():
        print("ERROR: Cannot connect to Ollama. Please ensure Ollama is running.")
        return

    reports = runner.run_full_experiment(
        num_samples=args.samples,
        use_llm_judge=args.llm_judge,
    )

    print("\n" + "="*70)
    print("EXPERIMENT COMPLETE")
    print("="*70)


if __name__ == "__main__":
    main()