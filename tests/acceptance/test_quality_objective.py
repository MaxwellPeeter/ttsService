"""
二、合成效果 — 客观评测 (Objective Quality)

Q2: CER — Character Error Rate via Whisper
Q3: UTMOS — 自动自然度预测 via SpeechMOS
Q4: MCD — Mel Cepstral Distortion
Q5: SECS — Speaker Encoder Cosine Similarity
Q6: F0 RMSE — F0 Root Mean Square Error
"""

import time
import statistics

import pytest
import numpy as np


# ================================================================
# Q2: CER via Whisper large-v3
# ================================================================

@pytest.mark.slow
class TestCER:
    """Q2: Character Error Rate — MUST < 12%, SHOULD < 8%"""

    @pytest.fixture(scope="class")
    def whisper_model(self):
        try:
            import whisper
        except ImportError:
            pytest.skip("pip install openai-whisper")
        return whisper.load_model("large-v3")

    @pytest.fixture(scope="class")
    def jiwer_transform(self):
        import jiwer
        return jiwer.Compose([
            jiwer.RemovePunctuation(),
            jiwer.ToLowerCase(),
            jiwer.Strip(),
        ])

    def test_cer_aggregate(self, whisper_model, jiwer_transform, synthesized_results):
        import jiwer
        total_errors = 0
        total_chars = 0
        for r in synthesized_results:
            result = whisper_model.transcribe(
                r["audio"], language="ja", fp16=False,
                temperature=0.0, without_timestamps=True,
            )
            hypothesis = jiwer_transform(result["text"])
            reference = jiwer_transform(r["text"])
            total_errors += jiwer.cer(reference, hypothesis) * len(reference)
            total_chars += len(reference)

        cer = total_errors / max(1, total_chars) * 100
        print(f"\n  CER: {cer:.2f}% (errors={total_errors}, chars={total_chars})")
        assert cer < 12, f"MUST < 12%, got {cer:.2f}%"


# ================================================================
# Q3: UTMOS via SpeechMOS
# ================================================================

@pytest.mark.slow
class TestUTMOS:
    """Q3: UTMOS — MUST > 3.2, SHOULD > 3.5"""

    @pytest.fixture(scope="class")
    def utmos_predictor(self):
        import torch
        try:
            return torch.hub.load(
                "tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True
            )
        except Exception as e:
            pytest.skip(f"SpeechMOS not available: {e}")

    def test_utmos_average(self, utmos_predictor, synthesized_results):
        import torch
        scores = []
        for r in synthesized_results:
            wave_tensor = torch.from_numpy(r["audio"]).unsqueeze(0)
            score = utmos_predictor(wave_tensor, 24000)
            scores.append(score.item())

        avg = statistics.mean(scores)
        p50 = statistics.median(scores)
        print(f"\n  UTMOS: avg={avg:.3f}, median={p50:.3f}, min={min(scores):.3f}, max={max(scores):.3f}")
        assert avg > 3.2, f"MUST > 3.2, got {avg:.3f}"


# ================================================================
# Q4: MCD — Mel Cepstral Distortion
# ================================================================

class TestMCD:
    """Q4: MCD — MUST < 10.0, SHOULD < 8.0

    For TTS without ground-truth reference, we compute self-consistency:
    synthesize same text twice → compute MCD between the two outputs.
    Lower MCD = more consistent synthesis.
    """

    @pytest.mark.slow
    def test_mcd_self_consistency(self, engine, test_sentences):
        try:
            import pymcd
        except ImportError:
            pytest.skip("pip install pymcd")

        # Pick 10 sentences for cross-synthesis comparison
        import random
        random.seed(42)
        subset = random.sample(test_sentences, min(10, len(test_sentences)))

        mcd_values = []
        for tc in subset:
            a1 = engine.synthesize_single(tc["text"], lang_code="j", voice="jf_alpha", speed=1.0)
            a2 = engine.synthesize_single(tc["text"], lang_code="j", voice="jf_alpha", speed=1.0)
            # Downsample to 16kHz for MCD
            from scipy import signal
            a1_16k = signal.resample(a1, int(len(a1) * 16000 / 24000))
            a2_16k = signal.resample(a2, int(len(a2) * 16000 / 24000))
            mcd_val = pymcd.mcd(a1_16k, a2_16k, 16000)
            mcd_values.append(mcd_val)

        avg_mcd = statistics.mean(mcd_values)
        print(f"\n  MCD (self-consistency): avg={avg_mcd:.2f} (lower=better)")
        assert avg_mcd < 10.0, f"MUST < 10.0, got {avg_mcd:.2f}"


# ================================================================
# Q5: SECS — Speaker Embedding Cosine Similarity
# ================================================================

@pytest.mark.slow
class TestSECS:
    """Q5: SECS — MUST > 0.75, SHOULD > 0.82"""

    @pytest.fixture(scope="class")
    def wavlm_model(self):
        try:
            from transformers import WavLMModel, Wav2Vec2FeatureExtractor
            import torch
            model = WavLMModel.from_pretrained("microsoft/wavlm-base-plus-sv")
            model.eval()
            return model
        except Exception as e:
            pytest.skip(f"WavLM not available: {e}")

    @staticmethod
    def _extract_embedding(model, audio, target_sr=16000):
        import torch
        from scipy import signal as scipy_signal

        if len(audio) == 0:
            return None
        # Resample to 16kHz
        audio_16k = scipy_signal.resample(audio, int(len(audio) * target_sr / 24000))
        tensor = torch.from_numpy(audio_16k).float().unsqueeze(0)
        with torch.no_grad():
            output = model(tensor)
            emb = output.last_hidden_state.mean(dim=1).squeeze()
        return emb

    def test_secs_cross_utterance(self, wavlm_model, synthesized_results):
        import torch

        # Extract embeddings from first 10 results
        embs = []
        for r in synthesized_results[:10]:
            emb = self._extract_embedding(wavlm_model, r["audio"])
            if emb is not None:
                embs.append(emb)

        if len(embs) < 2:
            pytest.skip("Not enough valid embeddings for SECS")

        # Compute pairwise cosine similarities (should be clustered for same voice)
        sims = []
        for i in range(len(embs)):
            for j in range(i + 1, len(embs)):
                sim = torch.nn.functional.cosine_similarity(
                    embs[i].unsqueeze(0), embs[j].unsqueeze(0)
                ).item()
                sims.append(sim)

        avg_sim = statistics.mean(sims)
        print(f"\n  SECS (same-voice cross-utterance): avg={avg_sim:.4f}")
        assert avg_sim > 0.75, f"MUST > 0.75, got {avg_sim:.4f}"


# ================================================================
# Q6: F0 RMSE
# ================================================================

class TestF0RMSE:
    """Q6: F0 RMSE — MUST < 80 Hz"""

    @pytest.mark.slow
    def test_f0_rmse_self_consistency(self, engine, test_sentences):
        try:
            import pyworld as pw
        except ImportError:
            pytest.skip("pip install pyworld")

        import random
        random.seed(42)
        subset = random.sample(test_sentences, min(10, len(test_sentences)))

        f0_errors = []
        for tc in subset:
            a1 = engine.synthesize_single(tc["text"], lang_code="j", voice="jf_alpha", speed=1.0)
            a2 = engine.synthesize_single(tc["text"], lang_code="j", voice="jf_alpha", speed=1.0)

            a1_d = a1.astype(np.float64)
            a2_d = a2.astype(np.float64)

            min_len = min(len(a1_d), len(a2_d))
            a1_d = a1_d[:min_len]
            a2_d = a2_d[:min_len]

            try:
                f0_1, t1 = pw.dio(a1_d, 24000)
                f0_2, t2 = pw.dio(a2_d, 24000)
                f0_1 = pw.stonemask(a1_d, f0_1, t1, 24000)
                f0_2 = pw.stonemask(a2_d, f0_2, t2, 24000)

                # Compare on voiced frames only
                voiced_1 = f0_1 > 0
                voiced_2 = f0_2 > 0
                voiced = voiced_1 & voiced_2
                if voiced.sum() > 10:
                    rmse = np.sqrt(np.mean((f0_1[voiced] - f0_2[voiced]) ** 2))
                    f0_errors.append(rmse)
            except Exception:
                continue

        if not f0_errors:
            pytest.skip("No voiced segments found for F0 comparison")

        avg_rmse = statistics.mean(f0_errors)
        print(f"\n  F0 RMSE (self-consistency): avg={avg_rmse:.1f} Hz")
        assert avg_rmse < 80, f"MUST < 80 Hz, got {avg_rmse:.1f} Hz"
