"""Abstract cache interface for TTS synthesis results."""

from abc import ABC, abstractmethod


class BaseCache(ABC):
    """Cache interface. Implementations: RedisCache, DiskCache, etc."""

    @abstractmethod
    def get(self, model_digest: str, text: str, lang: str, voice: str, speed: float) -> bytes | None:
        """Return cached WAV bytes, or None on miss."""
        ...

    @abstractmethod
    def set(self, model_digest: str, text: str, lang: str, voice: str, speed: float,
            wav_bytes: bytes, duration_s: float) -> None:
        """Store WAV bytes with metadata."""
        ...

    @abstractmethod
    def stats(self) -> dict:
        """Return {"hits": N, "misses": N, ...} for monitoring."""
        ...

    @abstractmethod
    def close(self) -> None:
        """Release any resources."""
        ...
