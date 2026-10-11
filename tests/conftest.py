"""Shared fixtures and test configuration for DuiZhang."""

import os
import shutil
import tempfile

import pytest

from duizhang.core.config import Config


@pytest.fixture
def temp_data_dir():
    """Create a temporary data directory for isolated tests."""
    temp_dir = tempfile.mkdtemp()
    yield temp_dir
    shutil.rmtree(temp_dir, ignore_errors=True)


@pytest.fixture
def config(temp_data_dir):
    """Create a test configuration with isolated data directory."""
    cfg = Config()
    cfg.paths._data_dir = temp_data_dir
    cfg.ensure_directories()
    return cfg


@pytest.fixture
def sample_couplet_pair():
    """Return a sample couplet pair for testing."""
    return ("春风送暖入屠苏", "冬雪飘香出杏林")


@pytest.fixture
def sample_couplet_pairs():
    """Return multiple sample couplet pairs for testing."""
    return [
        ("春风送暖", "冬雪飘香"),
        ("山高月小", "水落石出"),
        ("风和日丽", "鸟语花香"),
        ("天高云淡", "水远山长"),
        ("花开富贵", "竹报平安"),
    ]


@pytest.fixture
def sample_couplet_dir(temp_data_dir, sample_couplet_pairs):
    """Create a temporary couplet data directory with test data."""
    couplet_dir = os.path.join(temp_data_dir, "couplet")
    os.makedirs(couplet_dir, exist_ok=True)

    with open(os.path.join(couplet_dir, "in.txt"), "w", encoding="utf-8") as f:
        for first, _ in sample_couplet_pairs:
            f.write(first + "\n")

    with open(os.path.join(couplet_dir, "out.txt"), "w", encoding="utf-8") as f:
        for _, second in sample_couplet_pairs:
            f.write(second + "\n")

    return couplet_dir
