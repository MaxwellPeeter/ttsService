"""Shared test fixtures and configuration."""

import sys
import pytest
from pathlib import Path

# Ensure src is importable
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


@pytest.fixture(autouse=True)
def reset_engine():
    """Reset engine state before each test."""
    kokoro_mod = sys.modules.get("tts_service.engines.kokoro")
    if kokoro_mod is not None:
        # Reset the global engine instance
        kokoro_mod.engine._model = None
        kokoro_mod.engine._pipelines.clear()
        kokoro_mod.engine._model_loaded = False
    yield


@pytest.fixture
def mock_config(monkeypatch, tmp_path):
    """Provide a mock configuration."""
    config_dir = tmp_path / "tts_models"
    config_dir.mkdir(parents=True, exist_ok=True)

    from tts_service.settings import TTSConfig
    config = TTSConfig.__new__(TTSConfig)
    config._config_path = "config/config.yaml"
    config._data = {
        "hf_hub_cache": str(config_dir),
        "engines": {
            "default": "kokoro",
            "kokoro": {
                "type": "kokoro",
                "repo_id": "hexgrad/Kokoro-82M",
                "device": "cpu",
                "use_fp16": False,
            },
        },
        "service": {
            "host": "0.0.0.0",
            "port": 8765,
            "max_text_length": 5000,
            "enable_streaming": True,
            "stream_chunk_size": 400,
        },
        "default_voices": {"a": "af_heart", "b": "bf_emma", "z": "zf_xiaoxiao"},
        "available_voices": {
            "a": ["af_heart", "af_bella"],
            "b": ["bf_emma"],
            "z": ["zf_xiaoxiao", "zf_xiaobei"],
        },
    }
    return config


@pytest.fixture
def mock_engine(monkeypatch, mock_config):
    """Provide a KokoroEngine with mocked kokoro library."""
    import sys
    import types
    import numpy as np

    # Patch config
    import tts_service.settings as settings_module
    monkeypatch.setattr(settings_module, "config", mock_config)

    # Remove cached modules for fresh import
    sys.modules.pop("tts_service.engines.kokoro", None)
    sys.modules.pop("tts_service.server", None)
    sys.modules.pop("tts_service.engines.base", None)

    # Mock torch
    import torch as real_torch
    monkeypatch.setattr(real_torch.cuda, "is_available", lambda: False)

    # Mock kokoro
    class MockKModel:
        def __init__(self, repo_id=None, config=None, model=None):
            self.repo_id = repo_id
        def to(self, device):
            return self
        def eval(self):
            return self
        @property
        def device(self):
            return "cpu"

    class MockResult:
        def __init__(self, graphemes, phonemes, audio):
            self.graphemes = graphemes
            self.phonemes = phonemes
            self.audio = audio
            self.tokens = None
            self.output = None

    class MockKPipeline:
        def __init__(self, lang_code, model=True, repo_id=None):
            self.lang_code = lang_code
            self.model = model
            self.repo_id = repo_id
            self.voices = {}
        def __call__(self, text, voice=None, speed=1, split_pattern=None):
            samples = 12000
            t = np.linspace(0, 0.5, samples, endpoint=False)
            audio = np.sin(2 * np.pi * 440 * t).astype(np.float32) * 0.1
            # Create a mock tensor that supports .cpu().numpy()
            class MockTensor:
                def cpu(self):
                    return self
                def numpy(self):
                    return audio
            audio_tensor = MockTensor()
            yield MockResult(text, "fake_phonemes", audio_tensor)
        def load_voice(self, voice):
            return real_torch.zeros(510, 256)
        def load_single_voice(self, voice):
            if voice in self.voices:
                return self.voices[voice]
            pack = real_torch.zeros(510, 256)
            self.voices[voice] = pack
            return pack

    kokoro_module = types.ModuleType("kokoro")
    kokoro_module.KModel = MockKModel
    kokoro_module.KPipeline = MockKPipeline
    sys.modules["kokoro"] = kokoro_module

    from tts_service.engines.kokoro import engine as new_engine
    return new_engine
