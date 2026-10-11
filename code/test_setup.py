# -*- coding: utf-8 -*-
"""Quick test script to verify the setup works."""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from constants import DEFAULT_CHAT_MODEL, DEFAULT_EMBED_MODEL
from data_loader import CoupletDataLoader
from ollama_client import OllamaClient
from metrics import compute_all_metrics


def quick_test():
    print("="*60)
    print("Quick Setup Test")
    print("="*60)

    print("\n1. Testing data loader...")
    loader = CoupletDataLoader()
    samples = loader.load_samples(5)
    for s in samples:
        print(f"   [{s.length}字] {s.first_line} | {s.second_line}")

    print("\n2. Testing Ollama connection...")
    client = OllamaClient()
    if client.check_connection():
        print("   Connection: OK")
    else:
        print("   Connection: FAILED")
        return

    print("\n3. Testing model availability...")
    models = client.list_models()
    print(f"   Found {len(models)} models")
    for m in models[:3]:
        name = m.get('name', 'unknown')
        print(f"   - {name}")

    print("\n4. Testing generation (2 samples, both modes)...")
    test_samples = samples[:2]

    for model in [DEFAULT_CHAT_MODEL, DEFAULT_EMBED_MODEL]:
        print(f"\n   Model: {model}")
        for think in [False, True]:
            print(f"   Thinking Mode: {'ON' if think else 'OFF'}")
            for sample in test_samples:
                prompt = f"""请为以下上联对出下联：
上联：{sample.first_line}
下联："""
                generated, latency = client.generate(
                    model, prompt, think=think, temperature=0.7
                )
                clean = generated.strip() if generated else "(无输出)"
                metrics = compute_all_metrics(
                    sample.first_line,
                    sample.second_line,
                    clean
                )
                print(f"     [{sample.first_line}] -> {clean[:20]}...")
                print(f"     Latency: {latency:.2f}s | POS: {metrics['pos_match']:.2f} | Tone: {metrics['tone_match']:.2f}")
            time.sleep(1)

    print("\n" + "="*60)
    print("Quick Test Complete!")
    print("="*60)


if __name__ == "__main__":
    quick_test()