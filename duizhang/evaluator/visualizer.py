"""Visualization utilities for couplet evaluation results."""

import os
import re
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


plt.rcParams["font.sans-serif"] = ["SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


class ResultVisualizer:
    """Creates radar charts and saves evaluation results."""

    @staticmethod
    def get_safe_filename(model_name: str) -> str:
        return re.sub(r'[\\/*?:"<>\s]', "_", model_name)

    @staticmethod
    def _setup_radar_chart(ax, angles, categories, y_max=1.0):
        ax.set_thetagrids(np.degrees(angles[:-1]), categories, fontsize=10)
        for label, angle in zip(ax.get_xticklabels(), angles[:-1]):
            if np.pi / 2 <= angle <= 3 * np.pi / 2:
                label.set_rotation(np.degrees(angle) + 180)
            else:
                label.set_rotation(np.degrees(angle))
            if abs(angle) < 0.01:
                label.set_horizontalalignment("left")
            elif abs(angle - np.pi) < 0.01:
                label.set_horizontalalignment("right")
            elif 0 < angle < np.pi:
                label.set_horizontalalignment("right")
            else:
                label.set_horizontalalignment("left")
        ax.set_rlabel_position(0)
        plt.yticks([0.2, 0.4, 0.6, 0.8, 1.0], ["0.2", "0.4", "0.6", "0.8", "1.0"], color="grey", size=8)
        plt.ylim(0, y_max)

    def visualize(
        self,
        evaluation_results: Dict,
        models_to_visualize: Optional[List[str]] = None,
        timestamp: str = "",
    ) -> List[str]:
        if not evaluation_results:
            return []

        if models_to_visualize is None:
            models_to_visualize = list(evaluation_results.keys())
        else:
            models_to_visualize = [m for m in models_to_visualize if m in evaluation_results]

        if not models_to_visualize:
            return []

        results_dir = f"results_{timestamp}" if timestamp else "results"
        os.makedirs(results_dir, exist_ok=True)

        safe_prefix = "comparison" if len(models_to_visualize) > 1 else self.get_safe_filename(models_to_visualize[0])

        models, metrics_data, metrics_llm_data, metrics_base_data = [], {}, {}, {}

        for model in models_to_visualize:
            results = evaluation_results.get(model)
            if results:
                models.append(model)
                for metric in results.get("avg_rule_metrics", {}):
                    metrics_data.setdefault(metric, [])
                for metric in results.get("avg_llm_metrics", {}):
                    metrics_llm_data.setdefault(metric, [])
                for metric in results.get("avg_base_metrics", {}):
                    metrics_base_data.setdefault(metric, [])

        for model in models_to_visualize:
            results = evaluation_results.get(model)
            if results:
                for metric in metrics_data:
                    metrics_data[metric].append(results["avg_rule_metrics"].get(metric, 0))
                for metric in metrics_llm_data:
                    metrics_llm_data[metric].append(results["avg_llm_metrics"].get(metric, 0))
                for metric in metrics_base_data:
                    metrics_base_data[metric].append(results["avg_base_metrics"].get(metric, 0))

        for name, data in [("metrics", metrics_data), ("metrics_llm", metrics_llm_data), ("metrics_base", metrics_base_data)]:
            if data:
                df = pd.DataFrame({"Model": models, **data})
                df.to_csv(f"{results_dir}/{safe_prefix}_{name}.csv", index=False, encoding="utf-8-sig")

        saved_files = []
        colors = plt.cm.tab10(np.linspace(0, 1, len(models)))

        viz_configs = [
            {"title": "Rule Metrics", "data": metrics_data, "file": f"{safe_prefix}_rule_radar"},
            {"title": "LLM Self-Eval", "data": metrics_llm_data, "file": f"{safe_prefix}_llm_radar"},
            {"title": "Base Metrics", "data": metrics_base_data, "file": f"{safe_prefix}_base_radar"},
        ]

        for config in viz_configs:
            if not config["data"]:
                continue
            categories = list(config["data"].keys())
            N = len(categories)
            if N == 0:
                continue

            angles = [n / float(N) * 2 * np.pi for n in range(N)]
            angles += angles[:1]

            plt.figure(figsize=(12, 10))
            ax = plt.subplot(111, polar=True)

            for i, (model, color) in enumerate(zip(models, colors)):
                values = [config["data"][metric][i] for metric in categories]
                values += values[:1]
                ax.plot(angles, values, linewidth=2, label=model, color=color)
                ax.fill(angles, values, alpha=0.1, color=color)

            self._setup_radar_chart(ax, angles, categories)
            plt.title(f"Couplet Generation - {config['title']}", fontsize=15, pad=20)
            plt.legend(loc="best")
            plt.tight_layout()
            png_path = f"{results_dir}/{config['file']}.png"
            svg_path = f"{results_dir}/{config['file']}.svg"
            plt.savefig(png_path, dpi=300)
            plt.savefig(svg_path)
            plt.close()
            saved_files.append(png_path)

        return saved_files
