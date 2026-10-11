# -*- coding: utf-8 -*-
"""Couplet data loader."""

import random
import sys
from pathlib import Path
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class CoupletSample:
    first_line: str
    second_line: str
    length: int


class CoupletDataLoader:
    def __init__(self, data_dir: Optional[str] = None):
        if data_dir is None:
            data_dir = Path("/Users/fred/Documents/GitHub/cycleuser/DuiZhang/data/couplet")
        else:
            data_dir = Path(data_dir)
        self.data_dir = data_dir

    def load_samples(self, max_samples: int = 100, min_len: int = 4, max_len: int = 20) -> List[CoupletSample]:
        in_file = self.data_dir / "in.txt"
        out_file = self.data_dir / "out.txt"

        if not in_file.exists() or not out_file.exists():
            print(f"Warning: Data files not found at {self.data_dir}")
            print(f"Using synthetic samples instead.")
            return self._generate_synthetic_samples(max_samples)

        with open(in_file, 'r', encoding='utf-8') as f:
            first_lines = [line.strip() for line in f.readlines() if line.strip()]

        with open(out_file, 'r', encoding='utf-8') as f:
            second_lines = [line.strip() for line in f.readlines() if line.strip()]

        pairs = []
        min_count = min(len(first_lines), len(second_lines))
        for i in range(min_count):
            f_len = len(first_lines[i])
            s_len = len(second_lines[i])
            if (f_len == s_len and min_len <= f_len <= max_len and
                first_lines[i] and second_lines[i]):
                pairs.append(CoupletSample(
                    first_line=first_lines[i],
                    second_line=second_lines[i],
                    length=f_len
                ))

        if len(pairs) > max_samples:
            pairs = random.sample(pairs, max_samples)

        print(f"Loaded {len(pairs)} couplet samples from {self.data_dir}")
        return pairs

    def _generate_synthetic_samples(self, max_samples: int) -> List[CoupletSample]:
        samples = [
            CoupletSample("春回大地", "福满人间", 4),
            CoupletSample("江山如画", "岁月如歌", 4),
            CoupletSample("科技创新", "文化传承", 4),
            CoupletSample("平安如意", "吉祥幸福", 4),
            CoupletSample("风和日丽", "鸟语花香", 4),
            CoupletSample("书山有路勤为径", "学海无涯苦作舟", 10),
            CoupletSample("青山看不厌", "绿水去何长", 8),
            CoupletSample("海阔凭鱼跃", "天高任鸟飞", 8),
            CoupletSample("梅花香自苦寒来", "宝剑锋从磨砺出", 10),
            CoupletSample("风声雨声读书声", "家事国事天下事", 8),
        ]
        result = []
        while len(result) < max_samples:
            for s in samples:
                if len(result) < max_samples:
                    result.append(s)
        print(f"Generated {len(result)} synthetic couplet samples")
        return result


if __name__ == "__main__":
    loader = CoupletDataLoader()
    samples = loader.load_samples(10)
    for s in samples:
        print(f"  [{s.length}字] 上联: {s.first_line} | 下联: {s.second_line}")