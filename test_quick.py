"""Quick test for DuiZhang core functionality."""

from duizhang.evaluator.metrics import RuleBasedMetrics


def main():
    print("=== DuiZhang Quick Test ===\n")

    # Test rule-based metrics
    input_line = "春风送暖"
    expected = "冬雪飘香"
    generated = "秋月寒江"

    print(f"Input:    {input_line}")
    print(f"Expected: {expected}")
    print(f"Generated: {generated}\n")

    rule_metrics = RuleBasedMetrics.compute_all(input_line, expected, generated)
    base_metrics = RuleBasedMetrics.compute_base(input_line, expected, generated)

    print("Rule Metrics:")
    for k, v in rule_metrics.items():
        print(f"  {k}: {v:.3f}")

    print("\nBase Metrics:")
    for k, v in base_metrics.items():
        print(f"  {k}: {v:.3f}")

    print("\n=== Quick Test Complete ===")


if __name__ == "__main__":
    main()
