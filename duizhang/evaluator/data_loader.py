"""Couplet data loading utilities."""

import os
import random
from typing import List, Tuple

from ..core.config import Config
from ..core.errors import DataLoadError


class CoupletDataLoader:
    """Loads and manages couplet pairs from data files."""

    def __init__(self, config: Config | None = None):
        self.config = config or Config()
        self.in_txt = self.config.paths.in_txt
        self.out_txt = self.config.paths.out_txt

    def load(self) -> List[Tuple[str, str]]:
        if not os.path.exists(self.in_txt) or not os.path.exists(self.out_txt):
            return []

        with open(self.in_txt, "r", encoding="utf-8") as f1, open(self.out_txt, "r", encoding="utf-8") as f2:
            first_lines = f1.readlines()
            second_lines = f2.readlines()

        min_lines = min(len(first_lines), len(second_lines))
        first_lines = first_lines[:min_lines]
        second_lines = second_lines[:min_lines]

        all_pairs = []
        for first, second in zip(first_lines, second_lines):
            first, second = first.strip(), second.strip()
            if first and second and len(first) == len(second):
                all_pairs.append((first, second))

        max_samples = self.config.evaluation.max_samples
        if len(all_pairs) > max_samples:
            return random.sample(all_pairs, max_samples)
        return all_pairs

    def select_diverse_samples(self, num_samples: int, all_pairs: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
        length_groups = {}
        for first, second in all_pairs:
            length = len(first)
            length_groups.setdefault(length, []).append((first, second))

        min_len = self.config.evaluation.reasonable_length_min
        max_len = self.config.evaluation.reasonable_length_max
        reasonable_lengths = [l for l in sorted(length_groups.keys()) if min_len <= l <= max_len]
        if not reasonable_lengths:
            reasonable_lengths = sorted(length_groups.keys())

        selected = []
        samples_per_length = max(1, num_samples // max(len(reasonable_lengths), 1))

        for length in reasonable_lengths:
            pairs = length_groups[length]
            selected.extend(random.sample(pairs, min(samples_per_length, len(pairs))))

        if len(selected) > num_samples:
            selected = random.sample(selected, num_samples)
        elif len(selected) < num_samples:
            remaining = [p for p in all_pairs if p not in selected]
            if remaining:
                selected.extend(random.sample(remaining, min(num_samples - len(selected), len(remaining))))

        return selected
