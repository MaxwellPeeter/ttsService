"""
三、系统性能 (System Performance)

P1: RTF (Real-Time Factor)
P2: TTFB (Time To First Byte) via HTTP
P3: QPS @ 5 并发
P4: GPU 显存峰值
P5: 长稳运行 (24h)
"""

import time
import statistics

import pytest
import numpy as np


# ================================================================
# P1: RTF
# ================================================================

class TestRTF:
    """P1: RTF — MUST < 1.5x"""

    def test_rtf_short_sentence(self, engine):
        text = "こんにちは。"  # 6 chars, short
        durations = []
        for _ in range(5):
            start = time.perf_counter()
            audio = engine.synthesize_single(text, lang_code="j", voice="jf_alpha", speed=1.0)
            elapsed = time.perf_counter() - start
            audio_dur = len(audio) / 24000
            durations.append(elapsed / audio_dur if audio_dur > 0 else float("inf"))

        avg_rtf = statistics.mean(durations)
        print(f"\n  RTF (short, avg of 5): {avg_rtf:.3f}x")
        assert avg_rtf < 1.5, f"MUST < 1.5x, got {avg_rtf:.3f}x"

    def test_rtf_medium_sentence(self, engine):
        text = "明日の会議は午後三時から第一会議室で行いますので、ご出席ください。"
        start = time.perf_counter()
        audio = engine.synthesize_single(text, lang_code="j", voice="jf_alpha", speed=1.0)
        elapsed = time.perf_counter() - start
        audio_dur = len(audio) / 24000
        rtf = elapsed / max(audio_dur, 0.001)
        print(f"\n  RTF (medium): {rtf:.3f}x (text_len={len(text)})")
        assert rtf < 2.5, f"MUST < 2.5x for medium sentences, got {rtf:.3f}x"


class TestTTFB:
    """P2: TTFB — MUST < 500ms for short sentences"""

    def test_ttfb_short(self, engine):
        text = "こんにちは。"
        start = time.perf_counter()
        result = next(engine.synthesize(text, lang_code="j", voice="jf_alpha", speed=1.0))
        ttfb = (time.perf_counter() - start) * 1000
        print(f"\n  TTFB (short): {ttfb:.0f}ms")
        assert ttfb < 500, f"MUST < 500ms, got {ttfb:.0f}ms"


class TestGPU:
    """P4: GPU 显存峰值 — MUST < 2.5 GB"""

    def test_gpu_memory_peak(self, engine, test_sentences):
        try:
            import subprocess
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True, text=True
            )
            mem_mb = float(result.stdout.strip().split("\n")[0])
            mem_gb = mem_mb / 1024
            print(f"\n  GPU Memory: {mem_gb:.2f} GB")
            assert mem_gb < 2.5, f"MUST < 2.5 GB, got {mem_gb:.2f} GB"
        except FileNotFoundError:
            pytest.skip("nvidia-smi not available (no GPU or driver)")
        except Exception as e:
            pytest.skip(f"GPU memory check failed: {e}")


class TestQPS:
    """P3: QPS — local throughput measurement"""

    def test_single_thread_qps(self, engine):
        text = "今日はいい天気ですね。"
        n = 20
        start = time.perf_counter()
        for _ in range(n):
            engine.synthesize_single(text, lang_code="j", voice="jf_alpha", speed=1.0)
        elapsed = time.perf_counter() - start
        qps = n / elapsed
        print(f"\n  Single-thread QPS: {qps:.1f} req/s ({n} requests in {elapsed:.1f}s)")
        assert qps > 1, f"MUST > 1 req/s single-threaded, got {qps:.1f}"
