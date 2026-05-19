"""Tests for FastAPI endpoints."""

import pytest
from fastapi.testclient import TestClient

# We need to mock before importing app.main
@pytest.fixture
def client(mock_engine):
    """Create TestClient with mocked engine."""
    from tts_service.server import app
    with TestClient(app) as c:
        yield c


class TestHealthEndpoint:
    """Test /health endpoint."""

    def test_health_returns_200(self, client):
        """Test health endpoint returns 200."""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert "device" in data
        assert "model_loaded" in data
        assert "available_languages" in data

    def test_health_model_loaded_after_startup(self, client):
        """Test health shows model loaded after startup event."""
        response = client.get("/health")
        data = response.json()
        # Model is loaded by the startup event in the mock
        assert data["model_loaded"] is True
        assert data["status"] == "ok"

    def test_health_available_languages(self, client):
        """Test health returns all language codes."""
        response = client.get("/health")
        data = response.json()
        assert "a" in data["available_languages"]
        assert "z" in data["available_languages"]


class TestEnginesEndpoint:
    """Test /engines endpoint."""

    def test_engines_returns_200(self, client):
        response = client.get("/engines")
        assert response.status_code == 200
        data = response.json()
        assert "active" in data
        assert "engines" in data
        assert isinstance(data["engines"], list)
        assert len(data["engines"]) >= 1

    def test_engines_has_required_fields(self, client):
        response = client.get("/engines")
        data = response.json()
        engine = data["engines"][0]
        assert "name" in engine
        assert "version" in engine
        assert "supported_languages" in engine
        assert "supported_formats" in engine


class TestVoicesEndpoint:
    """Test /voices endpoint."""

    def test_voices_returns_200(self, client):
        """Test voices endpoint returns 200."""
        response = client.get("/voices")
        assert response.status_code == 200
        data = response.json()
        assert "voices" in data
        assert "default_voices" in data

    def test_voices_contains_expected(self, client):
        """Test voices list contains expected entries."""
        response = client.get("/voices")
        data = response.json()
        voice_names = [v["name"] for v in data["voices"]]
        assert "af_heart" in voice_names
        assert "af_bella" in voice_names

    def test_voices_default_mapping(self, client):
        """Test default voice mapping is returned."""
        response = client.get("/voices")
        data = response.json()
        assert data["default_voices"]["a"] == "af_heart"


class TestTTSEndpoint:
    """Test POST /tts endpoint."""

    def test_tts_returns_wav(self, client):
        """Test TTS endpoint returns audio/wav."""
        response = client.post("/tts", json={
            "text": "Hello world",
            "lang": "a",
        })
        assert response.status_code == 200
        assert response.headers["content-type"] == "audio/wav"
        assert response.headers.get("X-Audio-Duration") is not None
        assert response.headers.get("X-Synthesis-Time") is not None
        # Check WAV magic bytes
        assert response.content[:4] == b"RIFF"
        assert response.content[8:12] == b"WAVE"

    def test_tts_with_voice_and_speed(self, client):
        """Test TTS with explicit voice and speed."""
        response = client.post("/tts", json={
            "text": "Hello world",
            "lang": "a",
            "voice": "af_bella",
            "speed": 1.5,
        })
        assert response.status_code == 200

    def test_tts_empty_text_rejected(self, client):
        """Test TTS with empty text returns 422."""
        response = client.post("/tts", json={
            "text": "",
            "lang": "a",
        })
        assert response.status_code == 422

    def test_tts_invalid_lang_rejected(self, client):
        """Test TTS with invalid language returns 422."""
        response = client.post("/tts", json={
            "text": "Hello",
            "lang": "x",
        })
        assert response.status_code == 422

    def test_tts_no_default_voice(self, client):
        """Test TTS with language that has no default voice returns 400."""
        response = client.post("/tts", json={
            "text": "Hola",
            "lang": "e",
        })
        assert response.status_code == 400

    def test_tts_speed_out_of_range(self, client):
        """Test TTS with speed out of range returns 422."""
        response = client.post("/tts", json={
            "text": "Hello",
            "lang": "a",
            "speed": 0.1,
        })
        assert response.status_code == 422

        response = client.post("/tts", json={
            "text": "Hello",
            "lang": "a",
            "speed": 3.0,
        })
        assert response.status_code == 422

    def test_tts_response_headers(self, client):
        """Test TTS response contains custom headers."""
        response = client.post("/tts", json={
            "text": "Hello world test",
            "lang": "a",
        })
        assert response.status_code == 200
        assert "X-Audio-Duration" in response.headers
        assert "X-Synthesis-Time" in response.headers
        assert "X-RTF" in response.headers


class TestTTSStreamEndpoint:
    """Test POST /tts/stream endpoint."""

    def test_stream_returns_wav_media_type(self, client):
        """Test stream endpoint returns streaming audio/wav."""
        response = client.post("/tts/stream", json={
            "text": "Hello world",
            "lang": "a",
        })
        assert response.status_code == 200
        assert response.headers["content-type"] == "audio/wav"

    def test_stream_has_sample_rate_header(self, client):
        """Test stream response has audio metadata headers."""
        response = client.post("/tts/stream", json={
            "text": "Hello",
            "lang": "a",
        })
        assert response.status_code == 200
        assert response.headers.get("X-Audio-Sample-Rate") == "24000"


class TestTTSSSEEndpoint:
    """Test POST /tts/sse endpoint."""

    def test_sse_returns_event_stream(self, client):
        """Test SSE endpoint returns text/event-stream."""
        response = client.post("/tts/sse", json={
            "text": "Hello world",
            "lang": "a",
        })
        assert response.status_code == 200
        assert "text/event-stream" in response.headers["content-type"]

    def test_sse_contains_done_event(self, client):
        """Test SSE stream contains [DONE] event."""
        response = client.post("/tts/sse", json={
            "text": "Hello world",
            "lang": "a",
        })
        body = response.text
        assert "data:" in body
        assert "audio_b64" in body
        assert "[DONE]" in body

    def test_sse_has_correct_headers(self, client):
        """Test SSE response has correct headers."""
        response = client.post("/tts/sse", json={
            "text": "Hello",
            "lang": "a",
        })
        assert response.headers.get("Cache-Control") == "no-cache"
        assert response.headers.get("Connection") == "keep-alive"


class TestAPIValidation:
    """Test API request validation edge cases."""

    def test_missing_text_field(self, client):
        """Test request without required text field."""
        response = client.post("/tts", json={
            "lang": "a",
        })
        assert response.status_code == 422

    def test_extra_fields_ignored(self, client):
        """Test that extra fields are ignored."""
        response = client.post("/tts", json={
            "text": "Hello",
            "lang": "a",
            "extra_field": "should be ignored",
        })
        assert response.status_code == 200

    def test_all_valid_languages(self, client):
        """Test TTS with all valid language codes."""
        for lang in ["a", "b", "e", "f", "h", "i", "j", "p", "z"]:
            response = client.post("/tts", json={
                "text": "Test",
                "lang": lang,
                "voice": f"test_voice",  # explicit voice to avoid default voice issue
            })
            # May be 400 if voice doesn't exist in mock but should not be 422
            assert response.status_code in [200, 400]

    def test_text_at_max_length(self, client):
        """Test TTS with text at max allowed length."""
        response = client.post("/tts", json={
            "text": "x" * 5000,
            "lang": "a",
        })
        assert response.status_code in [200, 400]
