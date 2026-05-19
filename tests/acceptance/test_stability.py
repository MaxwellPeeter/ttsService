"""
一、合成稳定性 (Synthesis Stability)

S1: 合成成功率
S2: WAV 输出合法性
S3: 音频时长合理性
"""

import wave
import io

import pytest
import numpy as np


class TestSynthesisSuccessRate:
    """S1: 合成成功率 — MUST > 99%"""

    def test_all_sentences_synthesized(self, synthesized_results, test_sentences):
        total = len(test_sentences)
        ok = sum(1 for r in synthesized_results if len(r["audio"]) > 0)
        rate = ok / total * 100
        print(f"\n  合成成功率: {ok}/{total} = {rate:.1f}%")
        assert rate > 99, f"MUST > 99%, got {rate:.1f}%"


class TestWavValidity:
    """S2: WAV 输出合法性 — MUST 100%"""

    @staticmethod
    def _validate_wav(wav_bytes):
        buf = io.BytesIO(wav_bytes)
        with wave.open(buf, "rb") as wf:
            assert wf.getnchannels() == 1, "must be mono"
            assert wf.getsampwidth() == 2, "must be 16-bit"
            assert wf.getframerate() == 24000, "must be 24000 Hz"
            frames = wf.readframes(wf.getnframes())
            samples = np.frombuffer(frames, dtype=np.int16)
            assert not np.all(samples == 0), "audio must not be silent"
        return True

    def test_wav_header_valid(self, any_result):
        assert any_result["wav_bytes"][:4] == b"RIFF", "missing RIFF header"
        assert any_result["wav_bytes"][8:12] == b"WAVE", "missing WAVE header"

    def test_all_wav_valid(self, synthesized_results):
        for r in synthesized_results:
            assert self._validate_wav(r["wav_bytes"]), f"invalid WAV: {r['id']}"
        print(f"\n  WAV 合法性: {len(synthesized_results)}/{len(synthesized_results)} OK")


class TestAudioDurationReasonable:
    """S3: 音频时长合理性 — MUST 100%"""

    def test_all_durations_in_range(self, synthesized_results):
        out_of_range = []
        for r in synthesized_results:
            dur = r["duration"]
            if dur < 0.3 or dur > 30.0:
                out_of_range.append((r["id"], dur))
        assert len(out_of_range) == 0, f"out-of-range durations: {out_of_range}"
        print(f"\n  时长范围: {min(r['duration'] for r in synthesized_results):.1f}s ~ "
              f"{max(r['duration'] for r in synthesized_results):.1f}s")
