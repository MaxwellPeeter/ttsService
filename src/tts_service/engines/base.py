"""Abstract base class for TTS engines.

All TTS engine adapters (Kokoro, Coqui, XTTS, etc.) must implement this interface.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, Generator, List, Optional, Tuple

import numpy as np


@dataclass
class SynthesisResult:
    """Standardized synthesis output across all engines.

    Attributes:
        graphemes: The input text segment that was synthesized.
        phonemes: Phoneme representation (engine-specific format).
        audio: Float32 numpy array of audio samples.
        sample_rate: Audio sample rate in Hz.
    """

    graphemes: str
    phonemes: str
    audio: np.ndarray
    sample_rate: int = 24000


@dataclass
class EngineMeta:
    """Metadata describing a TTS engine.

    Attributes:
        name: Unique engine identifier (e.g. "kokoro").
        version: Engine version string.
        description: Human-readable description.
        supported_languages: List of language codes this engine supports.
        supported_formats: List of output audio formats.
    """

    name: str
    version: str
    description: str = ""
    supported_languages: List[str] = field(default_factory=list)
    supported_formats: List[str] = field(default_factory=lambda: ["wav"])


class BaseTTSEngine(ABC):
    """Abstract interface for TTS engines.

    Each engine implementation must provide:
    - Model loading/unloading lifecycle
    - Text-to-speech synthesis (single and streaming)
    - Voice/language discovery
    - Status reporting
    """

    @abstractmethod
    def load(self) -> None:
        """Load the model and any required resources into memory/GPU."""
        ...

    @abstractmethod
    def unload(self) -> None:
        """Unload the model and free all resources."""
        ...

    @abstractmethod
    def synthesize(
        self,
        text: str,
        lang_code: str,
        voice: Optional[str] = None,
        speed: float = 1.0,
    ) -> Generator[SynthesisResult, None, None]:
        """Synthesize text to audio chunks.

        Args:
            text: Input text to synthesize.
            lang_code: Language code.
            voice: Voice name (engine-specific).
            speed: Speech speed modifier (1.0 = normal).

        Yields:
            SynthesisResult objects, one per audio segment.
        """
        ...

    def synthesize_single(
        self,
        text: str,
        lang_code: str,
        voice: Optional[str] = None,
        speed: float = 1.0,
    ) -> np.ndarray:
        """Synthesize text and return concatenated audio.

        Default implementation: collect all chunks and concatenate.
        Engines can override for optimized single-shot synthesis.

        Returns:
            Float32 numpy array of concatenated audio samples.
        """
        chunks = []
        for result in self.synthesize(text, lang_code, voice, speed):
            chunks.append(result.audio)
        if not chunks:
            return np.array([], dtype=np.float32)
        return np.concatenate(chunks)

    @abstractmethod
    def get_voices(self) -> Dict[str, List[str]]:
        """Get available voices grouped by language code.

        Returns:
            Dict mapping language code to list of voice names.
        """
        ...

    @abstractmethod
    def get_languages(self) -> List[str]:
        """Get list of supported language codes."""
        ...

    @abstractmethod
    def get_meta(self) -> EngineMeta:
        """Get engine metadata."""
        ...

    @abstractmethod
    def get_status(self) -> dict:
        """Get engine runtime status.

        Returns dict with keys like: device, model_loaded, sample_rate, etc.
        """
        ...

    def audio_to_wav_bytes(self, audio: np.ndarray, sample_rate: int = 24000) -> bytes:
        """Convert float32 numpy audio to WAV bytes. Shared utility."""
        import io
        import wave

        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)
        audio_int16 = (audio * 32767).astype(np.int16)

        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(audio_int16.tobytes())
        buffer.seek(0)
        return buffer.read()
