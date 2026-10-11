"""Test that the DuiZhang package is properly installed and importable."""

import sys


def test_import():
    import duizhang
    print(f"DuiZhang version: {duizhang.__version__}")
    assert duizhang.__version__ == "0.1.0"
    print("Import: OK")


def test_api():
    from duizhang import evaluate_couplet, ToolResult
    result = evaluate_couplet("春风送暖", "冬雪飘香", "秋月寒江")
    assert result.success is True
    assert result.metrics is not None
    print("API: OK")


def test_core():
    from duizhang.core.config import Config
    from duizhang.core.constants import APP_NAME, APP_VERSION
    assert APP_NAME == "DuiZhang"
    print("Core: OK")


def test_evaluator():
    from duizhang.evaluator.metrics import RuleBasedMetrics
    metrics = RuleBasedMetrics.compute_all("春风送暖", "冬雪飘香", "秋月寒江")
    assert len(metrics) == 6
    print("Evaluator: OK")


def test_tools():
    from duizhang.tools import TOOLS, dispatch
    assert len(TOOLS) == 3
    result = dispatch("nonexistent", {})
    assert result["success"] is False
    print("Tools: OK")


if __name__ == "__main__":
    tests = [test_import, test_api, test_core, test_evaluator, test_tools]
    failed = 0
    for test in tests:
        try:
            test()
        except Exception as e:
            print(f"FAILED: {test.__name__}: {e}")
            failed += 1

    if failed:
        print(f"\n{failed} test(s) failed!")
        sys.exit(1)
    else:
        print(f"\nAll {len(tests)} tests passed!")
