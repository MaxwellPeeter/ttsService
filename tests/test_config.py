"""Tests for configuration module."""

import os
import tempfile
from pathlib import Path


class TestTTSConfig:
    """Test TTSConfig class."""

    def test_default_config_no_file(self, monkeypatch, tmp_path):
        """Test config with no YAML file falls back to defaults."""
        from tts_service.settings import TTSConfig

        config = TTSConfig(config_path=str(tmp_path / "nonexistent.yaml"))
        assert config.repo_id == "hexgrad/Kokoro-82M"
        assert config.device == "cuda"
        assert config.use_fp16 is False
        assert config.host == "0.0.0.0"
        assert config.port == 8765
        assert config.max_text_length == 5000
        assert config.enable_streaming is True

    def test_config_from_yaml(self, tmp_path):
        """Test config loads from a valid YAML file."""
        import yaml
        from tts_service.settings import TTSConfig

        yaml_data = {
            "hf_hub_cache": str(tmp_path / "models"),
            "model": {
                "repo_id": "custom/repo",
                "device": "cpu",
                "use_fp16": True,
            },
            "service": {
                "host": "127.0.0.1",
                "port": 9999,
                "max_text_length": 1000,
                "enable_streaming": False,
            },
            "default_voices": {"a": "af_bella"},
            "available_voices": {"a": ["af_heart", "af_bella"]},
        }

        config_path = tmp_path / "test_config.yaml"
        with open(config_path, "w") as f:
            yaml.safe_dump(yaml_data, f)

        config = TTSConfig(config_path=str(config_path))
        assert config.repo_id == "custom/repo"
        assert config.device == "cpu"
        assert config.use_fp16 is True
        assert config.host == "127.0.0.1"
        assert config.port == 9999
        assert config.max_text_length == 1000
        assert config.enable_streaming is False
        assert config.default_voices == {"a": "af_bella"}

    def test_hf_hub_cache_creates_dir(self, tmp_path):
        """Test that HF_HUB_CACHE directory is created."""
        import yaml
        from tts_service.settings import TTSConfig

        cache_dir = tmp_path / "my_tts_cache"
        yaml_data = {"hf_hub_cache": str(cache_dir)}

        config_path = tmp_path / "config.yaml"
        with open(config_path, "w") as f:
            yaml.safe_dump(yaml_data, f)

        config = TTSConfig(config_path=str(config_path))
        assert cache_dir.exists()
        assert config.hf_hub_cache == str(cache_dir)

    def test_default_voices_property(self, mock_config):
        """Test default_voices property."""
        assert mock_config.default_voices["a"] == "af_heart"
        assert mock_config.default_voices["b"] == "bf_emma"
        assert mock_config.default_voices["z"] == "zf_xiaoxiao"

    def test_available_voices_property(self, mock_config):
        """Test available_voices property."""
        voices = mock_config.available_voices
        assert "a" in voices
        assert "af_heart" in voices["a"]
        assert "af_bella" in voices["a"]
        assert len(voices["b"]) == 1
