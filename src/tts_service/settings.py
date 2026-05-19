"""Configuration loader for TTS service."""

import os
import yaml
from pathlib import Path
from typing import Dict, List, Optional


class TTSConfig:
    """TTS service configuration."""

    def __init__(self, config_path: str = "config/config.yaml"):
        self._config_path = config_path
        self._data = {}
        self.load()

    def load(self):
        """Load configuration from YAML file."""
        config_file = Path(self._config_path)
        if not config_file.exists():
            # Try relative to this file's parent directory
            alt_path = Path(__file__).parent.parent / "config" / "config.yaml"
            if alt_path.exists():
                config_file = alt_path

        if config_file.exists():
            with open(config_file, "r", encoding="utf-8") as f:
                self._data = yaml.safe_load(f) or {}
        else:
            import logging
            logging.getLogger("tts_service.settings").warning(
                "Config file not found at %s, using defaults", self._config_path
            )
            self._data = {}

        # Apply HF cache directory from config
        hf_cache = self.hf_hub_cache
        if hf_cache:
            hf_cache = os.path.expandvars(hf_cache)
            os.environ["HF_HUB_CACHE"] = hf_cache
            os.makedirs(hf_cache, exist_ok=True)
            os.environ.setdefault("HF_HUB_OFFLINE", "1")

    @staticmethod
    def _expand(value: str) -> str:
        """Expand shell-style env vars ($HOME, etc.) in config strings."""
        return os.path.expandvars(value) if isinstance(value, str) and value else value

    @property
    def hf_hub_cache(self) -> Optional[str]:
        raw = self._data.get("hf_hub_cache", None)
        return self._expand(raw) if raw else None

    @property
    def model_config(self) -> dict:
        # New config structure: engines.kokoro
        engines = self._data.get("engines", {})
        kokoro_cfg = engines.get("kokoro", {})
        if kokoro_cfg:
            return kokoro_cfg
        # Fallback to old model section
        return self._data.get("model", {})

    @property
    def repo_id(self) -> str:
        return self.model_config.get("repo_id", "hexgrad/Kokoro-82M")

    @property
    def device(self) -> str:
        return self.model_config.get("device", "cuda")

    @property
    def use_fp16(self) -> bool:
        return self.model_config.get("use_fp16", False)

    @property
    def languages(self) -> Optional[List[str]]:
        """Languages to preload for the default engine (None = all)."""
        return self.model_config.get("languages", None)

    def engine_config(self, engine_name: str) -> dict:
        """Get configuration section for a specific engine."""
        engines = self._data.get("engines", {})
        return engines.get(engine_name, {})

    @property
    def local_config_path(self) -> str:
        return self._expand(self.model_config.get("local_config_path", ""))

    @property
    def local_model_path(self) -> str:
        return self._expand(self.model_config.get("local_model_path", ""))

    @property
    def logging_config(self) -> dict:
        return self._data.get("logging", {})

    @property
    def cache_config(self) -> dict:
        return self._data.get("cache", {})

    @property
    def service_config(self) -> dict:
        return self._data.get("service", {})

    @property
    def host(self) -> str:
        return self.service_config.get("host", "0.0.0.0")

    @property
    def port(self) -> int:
        return self.service_config.get("port", 8765)

    @property
    def max_text_length(self) -> int:
        return self.service_config.get("max_text_length", 5000)

    @property
    def enable_streaming(self) -> bool:
        return self.service_config.get("enable_streaming", True)

    @property
    def stream_chunk_size(self) -> int:
        return self.service_config.get("stream_chunk_size", 400)

    @property
    def default_voices(self) -> Dict[str, str]:
        return self._data.get("default_voices", {})

    @property
    def available_voices(self) -> Dict[str, List[str]]:
        return self._data.get("available_voices", {})


# Global config instance
config = TTSConfig()
