"""Tests for evaluator rule-based metrics."""

import pytest

from duizhang.evaluator.metrics import RuleBasedMetrics


class TestRuleBasedMetrics:

    def test_length_match_perfect(self):
        score = RuleBasedMetrics.check_length_match("春风送暖", "冬雪飘香", "冬雪飘香")
        assert score == 1.0

    def test_length_match_partial(self):
        score = RuleBasedMetrics.check_length_match("春风送暖", "冬雪飘香", "冬雪")
        assert score == pytest.approx(0.5, abs=0.01)

    def test_length_match_empty(self):
        score = RuleBasedMetrics.check_length_match("春风送暖", "冬雪飘香", "")
        assert score == 0.0

    def test_duplicate_match_no_dup(self):
        score, count, _ = RuleBasedMetrics.check_duplicate_match("春风送暖", "冬雪飘香", "秋月寒江")
        assert score == 1.0
        assert count == 0

    def test_duplicate_match_all_dup(self):
        score, count, _ = RuleBasedMetrics.check_duplicate_match("春风送暖", "冬雪飘香", "春风送暖")
        assert score == 0.0
        assert count == 4

    def test_pos_match(self):
        score = RuleBasedMetrics.check_pos_match("春风送暖", "冬雪飘香", "秋月寒江")
        assert 0.0 <= score <= 1.0

    def test_structure_match(self):
        score = RuleBasedMetrics.check_structure_match("春风送暖", "冬雪飘香", "秋月寒江")
        assert 0.0 <= score <= 1.0

    def test_tone_match(self):
        score = RuleBasedMetrics.check_tone_match("春风送暖", "冬雪飘香", "秋月寒江")
        assert 0.0 <= score <= 1.0

    def test_content_relevance(self):
        score = RuleBasedMetrics.check_content_relevance("春风送暖", "冬雪飘香", "秋月寒江")
        assert 0.0 <= score <= 1.0

    def test_imagery_correspondence(self):
        score = RuleBasedMetrics.check_imagery_correspondence("春风送暖", "冬雪飘香", "秋月寒江")
        assert 0.0 <= score <= 1.0

    def test_compute_all(self):
        metrics = RuleBasedMetrics.compute_all("春风送暖", "冬雪飘香", "秋月寒江")
        expected_keys = {"pos_match", "structure_match", "rhythm_match", "tone_match", "content_relevance", "imagery_correspondence"}
        assert set(metrics.keys()) == expected_keys
        for v in metrics.values():
            assert 0.0 <= v <= 1.0

    def test_compute_base(self):
        metrics = RuleBasedMetrics.compute_base("春风送暖", "冬雪飘香", "秋月寒江")
        assert "length_match" in metrics
        assert "no_duplicate" in metrics
