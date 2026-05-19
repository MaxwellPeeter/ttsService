"""Tests for Pydantic API models."""

import pytest
from pydantic import ValidationError


class TestTTSRequest:
    """Test TTSRequest model validation."""

    def test_valid_request_minimal(self):
        """Test minimal valid request with defaults."""
        from tts_service.schemas import TTSRequest
        req = TTSRequest(text="Hello world")
        assert req.text == "Hello world"
        assert req.lang == "a"
        assert req.voice is None
        assert req.speed == 1.0
        assert req.stream is False
        assert req.format == "wav"

    def test_valid_request_full(self):
        """Test full request with all parameters."""
        from tts_service.schemas import TTSRequest
        req = TTSRequest(
            text="Bonjour le monde",
            lang="f",
            voice="ff_siwis",
            speed=1.5,
            stream=True,
            format="wav",
        )
        assert req.lang == "f"
        assert req.voice == "ff_siwis"
        assert req.speed == 1.5
        assert req.stream is True

    def test_empty_text_rejected(self):
        """Test that empty text is rejected."""
        from tts_service.schemas import TTSRequest
        with pytest.raises(ValidationError):
            TTSRequest(text="")

    def test_text_too_long(self):
        """Test that overly long text is rejected."""
        from tts_service.schemas import TTSRequest
        with pytest.raises(ValidationError):
            TTSRequest(text="x" * 5001)

    def test_invalid_lang_code(self):
        """Test that invalid language code is rejected."""
        from tts_service.schemas import TTSRequest
        with pytest.raises(ValidationError):
            TTSRequest(text="Hello", lang="x")

    def test_speed_below_minimum(self):
        """Test that speed below 0.5 is rejected."""
        from tts_service.schemas import TTSRequest
        with pytest.raises(ValidationError):
            TTSRequest(text="Hello", speed=0.1)

    def test_speed_above_maximum(self):
        """Test that speed above 2.0 is rejected."""
        from tts_service.schemas import TTSRequest
        with pytest.raises(ValidationError):
            TTSRequest(text="Hello", speed=3.0)

    def test_invalid_format(self):
        """Test that invalid format is rejected."""
        from tts_service.schemas import TTSRequest
        # mp3 is valid per the format pattern
        req = TTSRequest(text="Hello", format="mp3")
        assert req.format == "mp3"
        # ogg is not in the allowed pattern
        with pytest.raises(ValidationError):
            TTSRequest(text="Hello", format="ogg")

    def test_all_valid_lang_codes(self):
        """Test all valid language codes are accepted."""
        from tts_service.schemas import TTSRequest
        for lang in ["a", "b", "e", "f", "h", "i", "j", "p", "z"]:
            req = TTSRequest(text="Test", lang=lang)
            assert req.lang == lang

    def test_speed_boundary_values(self):
        """Test speed at exact boundary values."""
        from tts_service.schemas import TTSRequest
        req = TTSRequest(text="Test", speed=0.5)
        assert req.speed == 0.5
        req = TTSRequest(text="Test", speed=2.0)
        assert req.speed == 2.0


class TestVoiceInfo:
    """Test VoiceInfo model."""

    def test_valid_voice_info(self):
        from tts_service.schemas import VoiceInfo
        v = VoiceInfo(name="af_heart", lang="a", lang_name="American English")
        assert v.name == "af_heart"
        assert v.lang == "a"
        assert v.lang_name == "American English"


class TestVoicesResponse:
    """Test VoicesResponse model."""

    def test_valid_response(self):
        from tts_service.schemas import VoicesResponse, VoiceInfo
        resp = VoicesResponse(
            voices=[
                VoiceInfo(name="af_heart", lang="a", lang_name="American English"),
            ],
            default_voices={"a": "af_heart"},
        )
        assert len(resp.voices) == 1
        assert resp.default_voices["a"] == "af_heart"


class TestHealthResponse:
    """Test HealthResponse model."""

    def test_valid_response(self):
        from tts_service.schemas import HealthResponse
        resp = HealthResponse(
            status="ok",
            device="cuda",
            model_loaded=True,
            available_languages=["a", "b", "z"],
        )
        assert resp.status == "ok"
        assert resp.device == "cuda"
        assert resp.model_loaded is True
