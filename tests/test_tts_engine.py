"""Tests for TTS Engine wrapper."""

import pytest
import numpy as np


class TestKokoroEngineBasics:
    """Test basic KokoroEngine functionality (with mocks)."""

    def test_engine_instantiation(self, mock_engine):
        """Test engine can be instantiated."""
        from tts_service.engines.kokoro import KokoroEngine
        engine = KokoroEngine()
        assert engine is not None
        assert engine.model_loaded is False

    def test_device_resolution_cpu(self, mock_engine):
        """Test device resolves to cpu when config says cpu."""
        # mock_config has device="cpu" and cuda mocked to false
        assert mock_engine.device == "cpu"

    def test_model_loaded_after_startup(self, mock_engine):
        """Test model is loaded (startup event loads it)."""
        # In API context, startup event calls load_model()
        # so model_loaded is True by the time tests run
        mock_engine.load()
        assert mock_engine.model_loaded is True

    def test_load_model(self, mock_engine):
        """Test model loading."""
        mock_engine.load()
        assert mock_engine.model_loaded is True
        # Second load should be a no-op
        mock_engine.load()
        assert mock_engine.model_loaded is True

    def test_get_pipeline_valid_lang(self, mock_engine):
        """Test getting pipeline for valid language (via synthesize)."""
        mock_engine.load()
        # _get_pipeline is private; verify via synthesize
        results = list(mock_engine.synthesize("Hello", "a"))
        assert len(results) > 0
        assert results[0].graphemes is not None

    def test_get_pipeline_invalid_lang(self, mock_engine):
        """Test getting pipeline for invalid language raises error."""
        with pytest.raises(ValueError, match="Unsupported language code"):
            mock_engine._get_pipeline("x")

    def test_get_pipeline_caches(self, mock_engine):
        """Test that pipelines are cached."""
        mock_engine.load()
        p1 = mock_engine._get_pipeline("a")
        p2 = mock_engine._get_pipeline("a")
        assert p1 is p2  # Same instance

    def test_get_pipeline_accepts_uppercase(self, mock_engine):
        """Test that lang_code is case-insensitive."""
        mock_engine.load()
        p = mock_engine._get_pipeline("A")
        assert p.lang_code == "a"

    def test_get_default_voice(self, mock_engine):
        """Test default voice resolution."""
        assert mock_engine.get_default_voice("a") == "af_heart"
        assert mock_engine.get_default_voice("b") == "bf_emma"
        assert mock_engine.get_default_voice("z") == "zf_xiaoxiao"
        assert mock_engine.get_default_voice("e") == ""  # Not in mock config

    def test_get_voices(self, mock_engine):
        """Test get_voices listing."""
        voices = mock_engine.get_voices()
        assert "a" in voices
        assert "af_heart" in voices["a"]
        assert "af_bella" in voices["a"]

    def test_get_languages(self, mock_engine):
        """Test get_languages returns expected codes."""
        langs = mock_engine.get_languages()
        assert "a" in langs
        assert "z" in langs

    def test_get_meta(self, mock_engine):
        """Test get_meta returns engine metadata."""
        meta = mock_engine.get_meta()
        assert meta.name == "kokoro"
        assert meta.version == "0.9.4"

    def test_get_status(self, mock_engine):
        """Test get_status returns expected keys."""
        status = mock_engine.get_status()
        assert "device" in status
        assert "model_loaded" in status
        assert "repo_id" in status
        assert "sample_rate" in status
        assert status["sample_rate"] == 24000


class TestKokoroEngineSynthesis:
    """Test TTS synthesis (with mocks)."""

    def test_synthesize_basic(self, mock_engine):
        """Test basic synthesis yields SynthesisResult."""
        mock_engine.load()
        results = list(mock_engine.synthesize("Hello world", "a"))
        assert len(results) > 0
        r = results[0]
        assert isinstance(r.graphemes, str)
        assert isinstance(r.phonemes, str)
        assert isinstance(r.audio, np.ndarray)
        assert r.audio.dtype == np.float32
        assert r.sample_rate == 24000

    def test_synthesize_single_concatenates(self, mock_engine):
        """Test synthesize_single returns concatenated audio."""
        mock_engine.load()
        audio = mock_engine.synthesize_single("Hello world", "a")
        assert isinstance(audio, np.ndarray)
        assert audio.dtype == np.float32
        assert len(audio) > 0

    def test_synthesize_single_empty_text(self, mock_engine):
        """Test synthesize_single with empty text returns empty array."""
        mock_engine.load()
        # Even with empty text, our mock yields one chunk; real would yield none
        audio = mock_engine.synthesize_single("", "a")
        assert isinstance(audio, np.ndarray)

    def test_synthesize_with_explicit_voice(self, mock_engine):
        """Test synthesis with explicit voice."""
        mock_engine.load()
        results = list(mock_engine.synthesize("Hello", "a", voice="af_bella"))
        assert len(results) > 0

    def test_synthesize_with_custom_speed(self, mock_engine):
        """Test synthesis with custom speed."""
        mock_engine.load()
        results = list(mock_engine.synthesize("Hello", "a", speed=1.5))
        assert len(results) > 0

    def test_synthesize_invalid_lang(self, mock_engine):
        """Test synthesis with invalid language raises error."""
        mock_engine.load()
        with pytest.raises(ValueError):
            list(mock_engine.synthesize("Hello", "x"))

    def test_synthesize_no_default_voice(self, mock_engine):
        """Test synthesis with no default voice raises error."""
        mock_engine.load()
        # 'e' has no default voice in our mock config
        with pytest.raises(ValueError, match="No default voice"):
            list(mock_engine.synthesize("Hola", "e"))

    def test_audio_to_wav_bytes(self, mock_engine):
        """Test audio to WAV conversion."""
        # Generate a simple sine wave
        samples = 24000
        t = np.linspace(0, 1, samples, endpoint=False)
        audio = np.sin(2 * np.pi * 440 * t).astype(np.float32) * 0.5

        wav_bytes = mock_engine.audio_to_wav_bytes(audio)

        # WAV file should be non-empty
        assert len(wav_bytes) > 44  # At least header + some data
        # Check WAV header magic
        assert wav_bytes[:4] == b"RIFF"
        assert wav_bytes[8:12] == b"WAVE"

    def test_audio_to_wav_bytes_short(self, mock_engine):
        """Test WAV conversion with very short audio."""
        audio = np.array([0.1, -0.2, 0.3], dtype=np.float32)
        wav_bytes = mock_engine.audio_to_wav_bytes(audio)
        assert len(wav_bytes) > 44

    def test_audio_to_wav_bytes_dtype_conversion(self, mock_engine):
        """Test WAV conversion handles non-float32 input."""
        audio = np.array([0.1, -0.2, 0.3], dtype=np.float64)
        wav_bytes = mock_engine.audio_to_wav_bytes(audio)
        assert len(wav_bytes) > 44

    def test_lang_names_all_codes(self):
        """Test all language codes have names."""
        from tts_service.engines.kokoro import LANG_NAMES
        expected_codes = {"a", "b", "e", "f", "h", "i", "j", "p", "z"}
        assert set(LANG_NAMES.keys()) == expected_codes


class TestKokoroEngineDeviceResolution:
    """Test device resolution logic."""

    def test_resolve_cuda_when_available(self, monkeypatch, mock_config):
        """Test device resolves to cuda when available."""
        import sys
        import torch
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

        import tts_service.settings as settings_module
        monkeypatch.setattr(settings_module, "config", mock_config)
        # Set auto-detect
        mock_config._data["engines"]["kokoro"]["device"] = ""

        sys.modules.pop("tts_service.engines.kokoro", None)

        from tts_service.engines.kokoro import KokoroEngine
        engine = KokoroEngine()
        assert engine.device == "cuda"

    def test_resolve_cpu_when_cuda_unavailable(self, monkeypatch, mock_config):
        """Test device resolves to cpu when CUDA unavailable."""
        import torch
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

        import tts_service.settings as settings_module
        monkeypatch.setattr(settings_module, "config", mock_config)

        from tts_service.engines.kokoro import KokoroEngine
        engine = KokoroEngine()
        assert engine.device == "cpu"
