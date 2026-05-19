"""Shared fixtures for Japanese TTS acceptance tests."""

import json
import sys
from pathlib import Path

import pytest
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

# ---- Constants ----
SAMPLE_RATE = 24000
VOICE = "jf_alpha"
LANG = "j"
SYNTH_DIR = Path(__file__).parent.parent.parent / "output" / "acceptance"


# ---- Test Data ----

@pytest.fixture(scope="module")
def test_sentences():
    """Load Japanese test sentences."""
    data_file = Path(__file__).parent / "test_data" / "ja_test_sentences.json"
    if not data_file.exists():
        pytest.skip(f"Test data not found: {data_file}. Run scripts/extract_test_sentences.py first.")
    return json.loads(data_file.read_text(encoding="utf-8"))


# ---- Engine ----

@pytest.fixture(scope="module")
def engine():
    # settings.py load() sets HF_HUB_CACHE + HF_HUB_OFFLINE from config.yaml
    from tts_service.settings import config  # noqa: F401  triggers config.yaml load
    from tts_service.service import init_service
    from tts_service.engines.registry import registry
    init_service()
    eng = registry.get_default()
    eng.load()
    return eng


# ---- Synthesized Audio Cache ----

@pytest.fixture(scope="module")
def synthesized_results(engine, test_sentences):
    """Synthesize all test sentences once per module (cached)."""
    results = []
    for tc in test_sentences:
        audio = engine.synthesize_single(tc["text"], lang_code=LANG, voice=VOICE, speed=1.0)
        wav = engine.audio_to_wav_bytes(audio)
        results.append({
            "id": tc["id"],
            "text": tc["text"],
            "audio": audio,
            "wav_bytes": wav,
            "duration": len(audio) / SAMPLE_RATE,
            "sample_rate": SAMPLE_RATE,
        })
    return results


# ---- Individual Audio Fixtures ----

@pytest.fixture
def any_result(synthesized_results):
    """Return any single synthesis result."""
    return synthesized_results[0]
