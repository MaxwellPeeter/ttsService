"""Kokoro TTS Engine adapter.

Implements BaseTTSEngine for the Kokoro-82M model.
Features:
- Lazy model loading (load on first use)
- Voice management with local file cache
- GPU/CPU device management
- Pipeline sharing across languages
- Synthesis result cache (Redis, model-aware keying)
"""

import hashlib
import os
import time
from typing import Dict, List, Optional, Generator

import torch
import numpy as np

from ..settings import config
from .base import BaseTTSEngine, SynthesisResult, EngineMeta
from ..utils.logging import get_logger

_log = get_logger("kokoro")

# Language code display mapping
LANG_NAMES = {
    "a": "American English",
    "b": "British English",
    "e": "Spanish",
    "f": "French",
    "h": "Hindi",
    "i": "Italian",
    "j": "Japanese",
    "p": "Brazilian Portuguese",
    "z": "Mandarin Chinese",
}

SAMPLE_RATE = 24000


class KokoroEngine(BaseTTSEngine):
    """Kokoro-82M TTS engine adapter.

    Uses kokoro.KModel and kokoro.KPipeline for synthesis.
    One KModel instance is shared across all language pipelines.
    """

    def __init__(self, languages: Optional[List[str]] = None, cache=None):
        self._model = None
        self._pipelines: Dict[str, object] = {}
        self._active_languages = self._resolve_languages(languages)
        self._device = self._resolve_device()
        self._model_loaded = False
        self._cache = cache               # BaseCache instance or None
        self._model_digest = ""
        if self._active_languages:
            _log.info("Active languages: %s", ", ".join(self._active_languages))
        _log.info("Device resolved: %s", self._device)

    def _resolve_languages(self, languages: Optional[List[str]]) -> Optional[List[str]]:
        """Resolve which languages are active. None = all 9."""
        if languages is None:
            return None
        valid = [lc.lower() for lc in languages if lc.lower() in LANG_NAMES]
        return valid if valid else None

    def _resolve_device(self) -> str:
        env_device = os.environ.get("TTS_DEVICE", "").strip()
        if env_device:
            if env_device == "cpu":
                return "cpu"
            if env_device.startswith("cuda"):
                if torch.cuda.is_available():
                    return env_device
                _log.warning("%s requested but no CUDA, falling back to CPU", env_device)
                return "cpu"

        cfg_device = config.device
        if cfg_device == "cpu":
            return "cpu"
        if torch.cuda.is_available():
            return "cuda"
        _log.warning("CUDA not available, falling back to CPU")
        return "cpu"

    # ================================================================
    # Lifecycle (BaseTTSEngine interface)
    # ================================================================

    def load(self) -> None:
        """Load the KModel and prepare for synthesis."""
        if self._model_loaded:
            return

        _log.info("Loading model from %s on %s...", config.repo_id, self._device)
        start = time.time()

        from kokoro import KModel

        local_config = config.local_config_path
        local_model = config.local_model_path

        if local_config and local_model and os.path.exists(local_config) and os.path.exists(local_model):
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            _log.info("Using local files: config=%s, model=%s", local_config, local_model)
            self._model = KModel(repo_id=config.repo_id, config=local_config, model=local_model)
        else:
            self._model = KModel(repo_id=config.repo_id)

        self._model = self._model.to(self._device).eval()
        self._model_loaded = True

        elapsed = time.time() - start
        _log.info("Model loaded in %.1fs", elapsed)

        # Compute model fingerprint for cache keying
        self._model_digest = self._compute_model_digest()
        if self._cache:
            _log.info("Cache enabled, model digest: %s", self._model_digest)

        # Pre-load pipelines for active languages
        if self._active_languages:
            _log.info("Pre-loading pipelines for: %s", ", ".join(self._active_languages))
            for lc in self._active_languages:
                try:
                    self._get_pipeline(lc)
                except Exception as e:
                    _log.warning("Failed to pre-load pipeline for '%s': %s", lc, e)

    def unload(self) -> None:
        """Unload model and free GPU memory."""
        self._model = None
        self._pipelines.clear()
        self._model_loaded = False
        _log.info("Model unloaded")

    # ================================================================
    # Synthesis (BaseTTSEngine interface)
    # ================================================================

    def synthesize(
        self,
        text: str,
        lang_code: str,
        voice: Optional[str] = None,
        speed: float = 1.0,
    ) -> Generator[SynthesisResult, None, None]:
        """Synthesize text to audio chunks.

        Yields SynthesisResult objects, one per audio segment.
        """
        if voice is None:
            voice = self.get_default_voice(lang_code)
            if not voice:
                raise ValueError(f"No default voice for language '{lang_code}'")

        pipeline = self._get_pipeline(lang_code)
        split_pattern = r"\n+" if lang_code in "ab" else None

        generator = pipeline(text, voice=voice, speed=speed, split_pattern=split_pattern)

        for result in generator:
            if result.audio is not None:
                audio_np = result.audio.cpu().numpy()
                yield SynthesisResult(
                    graphemes=result.graphemes,
                    phonemes=result.phonemes,
                    audio=audio_np,
                    sample_rate=SAMPLE_RATE,
                )

    # ================================================================
    # Voice & Language (BaseTTSEngine interface)
    # ================================================================

    def get_voices(self) -> Dict[str, List[str]]:
        return config.available_voices

    def get_languages(self) -> List[str]:
        if self._active_languages:
            return self._active_languages
        return list(LANG_NAMES.keys())

    def get_meta(self) -> EngineMeta:
        return EngineMeta(
            name="kokoro",
            version="0.9.4",
            description="Kokoro-82M open-weight TTS model",
            supported_languages=self.get_languages(),
            supported_formats=["wav"],
        )

    def get_status(self) -> dict:
        return {
            "device": self._device,
            "model_loaded": self._model_loaded,
            "repo_id": config.repo_id,
            "sample_rate": SAMPLE_RATE,
            "cuda_available": torch.cuda.is_available(),
        }

    def get_default_voice(self, lang_code: str) -> str:
        return config.default_voices.get(lang_code, "")

    # ================================================================
    # Cache-aware synthesis
    # ================================================================

    def synthesize_single(
        self, text: str, lang_code: str, voice: str | None = None, speed: float = 1.0
    ) -> np.ndarray:
        """Synthesize text, checking cache first.

        Returns (audio, cache_hit: bool) — cache_hit is True when served from Redis.
        """
        voice = voice or self.get_default_voice(lang_code)
        t0 = time.perf_counter()

        # Cache: skip GPU if hit
        if self._cache and self._model_digest:
            cached = self._cache.get(self._model_digest, text, lang_code, voice, speed)
            if cached is not None:
                elapsed = (time.perf_counter() - t0) * 1000
                _log.info("Cache HIT, digest=%s, elapsed=%.1fms",
                          self._model_digest, elapsed)
                return np.frombuffer(cached, dtype=np.float32)

        _log.info("Cache MISS, digest=%s", self._model_digest)
        audio = super().synthesize_single(text, lang_code, voice, speed)

        # Cache: store result
        if self._cache and self._model_digest and len(audio) > 0:
            wav_bytes = self.audio_to_wav_bytes(audio)
            self._cache.set(
                self._model_digest, text, lang_code, voice, speed,
                wav_bytes, len(audio) / SAMPLE_RATE,
            )

        return audio

    # ================================================================
    # Internal helpers
    # ================================================================

    @property
    def model_loaded(self) -> bool:
        return self._model_loaded

    @property
    def device(self) -> str:
        return self._device

    def _compute_model_digest(self) -> str:
        """Fingerprint model file for cache-key invalidation on model update."""
        path = config.local_model_path
        if not path:
            return "remote"
        path = os.path.expandvars(path)
        if not os.path.exists(path):
            return "unknown"
        try:
            with open(path, "rb") as f:
                head = f.read(65536)
            size = os.path.getsize(path)
            return hashlib.sha256(head + str(size).encode()).hexdigest()[:12]
        except OSError:
            return "error"
        return self._device

    def _get_pipeline(self, lang_code: str):
        """Get or create a KPipeline for the given language code."""
        lang_code = lang_code.lower()
        if lang_code not in LANG_NAMES:
            raise ValueError(
                f"Unsupported language code: '{lang_code}'. "
                f"Supported: {list(LANG_NAMES.keys())}"
            )
        if self._active_languages and lang_code not in self._active_languages:
            raise ValueError(
                f"Language '{lang_code}' not configured for this engine. "
                f"Active: {self._active_languages}"
            )

        if lang_code not in self._pipelines:
            from kokoro import KPipeline

            _log.debug("Creating pipeline for lang_code='%s'", lang_code)
            pipeline = KPipeline(
                lang_code=lang_code,
                model=self._model if self._model_loaded else True,
                repo_id=config.repo_id,
            )
            self._patch_voice_loading(pipeline)
            self._pipelines[lang_code] = pipeline

        return self._pipelines[lang_code]

    def _resolve_voice_path(self, voice_name: str) -> Optional[str]:
        hf_cache = os.environ.get("HF_HUB_CACHE", "") or (config.hf_hub_cache or "")
        if not hf_cache:
            return None

        legacy_path = os.path.join(
            hf_cache, config.repo_id.replace("/", os.sep), "voices", f"{voice_name}.pt"
        )
        if os.path.isfile(legacy_path):
            return legacy_path

        if voice_name.endswith(".pt") and os.path.isfile(voice_name):
            return voice_name

        return None

    def _patch_voice_loading(self, pipeline):
        original_load_single = pipeline.load_single_voice

        def patched_load_single(voice: str):
            if voice in pipeline.voices:
                return pipeline.voices[voice]
            local_path = self._resolve_voice_path(voice)
            if local_path:
                _log.info("Loading voice from local: %s", local_path)
                pack = torch.load(local_path, weights_only=True)
                pipeline.voices[voice] = pack
                return pack
            # Offline: no network fallback — fail fast with clear message
            hf_cache = os.environ.get("HF_HUB_CACHE", "") or (config.hf_hub_cache or "")
            raise FileNotFoundError(
                f"Voice file not found locally: '{voice}.pt'. "
                f"Download: bash scripts/download_models.sh. "
                f"Expected: {os.path.join(hf_cache, config.repo_id.replace('/', os.sep), 'voices', voice + '.pt')}"
            )

        pipeline.load_single_voice = patched_load_single


# Backward-compatible global instance (deprecated, use EngineRegistry instead)
engine = KokoroEngine()
