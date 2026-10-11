"""Tests for couplet data loader."""

import os

from duizhang.core.config import Config
from duizhang.evaluator.data_loader import CoupletDataLoader


class TestDataLoader:

    def test_load_empty_files(self, config):
        loader = CoupletDataLoader(config)
        pairs = loader.load()
        assert pairs == []

    def test_load_with_data(self, config, sample_couplet_dir):
        config.paths._data_dir = os.path.dirname(sample_couplet_dir)
        loader = CoupletDataLoader(config)
        pairs = loader.load()
        assert len(pairs) == 5
        assert all(len(first) == len(second) for first, second in pairs)

    def test_select_diverse_samples(self, config, sample_couplet_pairs):
        loader = CoupletDataLoader(config)
        selected = loader.select_diverse_samples(3, sample_couplet_pairs)
        assert len(selected) <= 3

    def test_select_diverse_samples_all(self, config, sample_couplet_pairs):
        loader = CoupletDataLoader(config)
        selected = loader.select_diverse_samples(100, sample_couplet_pairs)
        assert len(selected) == 5
