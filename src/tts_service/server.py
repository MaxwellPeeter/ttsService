"""FastAPI application for TTS service.

Endpoints:
- GET  /health               - Health check
- GET  /engines               - List available engines
- GET  /voices                - List available voices
- POST /tts                   - Single-shot TTS
- POST /tts/stream            - Streaming TTS (raw PCM)
- POST /tts/sse               - Streaming TTS (Server-Sent Events)
"""

import time
import base64
import uuid
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .settings import config
from .schemas import TTSRequest, VoicesResponse, VoiceInfo, HealthResponse
from .engines.kokoro import LANG_NAMES, SAMPLE_RATE
from .service import startup as svc_startup, shutdown as svc_shutdown
from .engines.registry import registry
from .utils.logging import setup_logging, get_logger, set_request_id

_log = get_logger("server")

app = FastAPI(
    title="TTS Service",
    description="Multi-engine Text-to-Speech API",
    version="2.0.0",
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# Middleware — Request ID
# ============================================================

@app.middleware("http")
async def request_id_middleware(request: Request, call_next):
    req_id = request.headers.get("X-Request-ID", uuid.uuid4().hex[:8])
    request.state.req_id = req_id
    set_request_id(req_id)     # inject into all log lines for this request
    t0 = time.perf_counter()
    response = await call_next(request)
    elapsed = (time.perf_counter() - t0) * 1000
    response.headers["X-Request-ID"] = req_id
    # Skip logging for static files (CSS/JS/favicon)
    if not request.url.path.startswith("/ui/") or request.url.path == "/ui":
        _log.info("%s %s status=%d %.1fms",
                  request.method, request.url.path, response.status_code, elapsed)
    return response


# ============================================================
# Startup / Shutdown
# ============================================================

@app.on_event("startup")
async def startup():
    _log.info("Starting TTS Service...")
    # Init logging from config
    log_cfg = config.logging_config
    setup_logging(
        level=log_cfg.get("level", "INFO"),
        json_format=log_cfg.get("format") == "json",
        file_dir=log_cfg.get("file", {}).get("dir") if log_cfg.get("file", {}).get("enabled") else None,
        rotation=log_cfg.get("file", {}).get("rotation", "midnight"),
        backup_count=log_cfg.get("file", {}).get("backup_count", 30),
    )
    try:
        svc_startup()
        _log.info("Service started successfully")
        # Mount Web UI static files
        static_dir = Path(__file__).parent.parent.parent / "static"
        if static_dir.exists():
            app.mount("/ui", StaticFiles(directory=str(static_dir), html=True), name="ui")
            _log.info("Web UI mounted at /ui")
    except Exception as e:
        _log.exception("Failed to start")
        raise


@app.on_event("shutdown")
async def shutdown():
    _log.info("Shutting down...")
    svc_shutdown()


# ============================================================
# Endpoints
# ============================================================

@app.get("/health", response_model=HealthResponse)
async def health():
    eng = registry.get_default()
    status_info = eng.get_status()
    return HealthResponse(
        status="ok" if status_info["model_loaded"] else "degraded",
        device=status_info["device"],
        model_loaded=status_info["model_loaded"],
        available_languages=eng.get_languages(),
    )


@app.get("/engines")
async def list_engines():
    """List all registered TTS engines with metadata."""
    eng = registry.get_default()
    meta = eng.get_meta()
    return {
        "active": registry.default_name,
        "engines": [
            {
                "name": meta.name,
                "version": meta.version,
                "description": meta.description,
                "supported_languages": meta.supported_languages,
                "supported_formats": meta.supported_formats,
            }
        ],
    }


@app.get("/voices", response_model=VoicesResponse)
async def list_voices():
    eng = registry.get_default()
    voices = []
    for lang_code, voice_list in eng.get_voices().items():
        for voice_name in voice_list:
            voices.append(VoiceInfo(
                name=voice_name,
                lang=lang_code,
                lang_name=LANG_NAMES.get(lang_code, lang_code),
            ))
    return VoicesResponse(voices=voices, default_voices=config.default_voices)


@app.post("/tts")
async def synthesize(req: TTSRequest, request: Request):
    """Single-shot TTS: returns complete WAV audio."""
    eng = registry.get_default()
    if not eng.model_loaded:
        eng.load()

    voice = req.voice or eng.get_default_voice(req.lang)
    if not voice:
        raise HTTPException(status_code=400, detail=f"No voice for language '{req.lang}'")

    try:
        start = time.time()
        audio = eng.synthesize_single(req.text, req.lang, voice, req.speed)
        elapsed = time.time() - start

        if len(audio) == 0:
            raise HTTPException(status_code=500, detail="Synthesis produced no audio")

        wav_bytes = eng.audio_to_wav_bytes(audio)
        duration = len(audio) / SAMPLE_RATE

        _log.info("POST /tts lang=%s voice=%s speed=%.1f text_len=%d audio_len=%.1fs total=%.0fms rtf=%.2fx",
                  req.lang, voice, req.speed, len(req.text),
                  duration, elapsed * 1000, elapsed / duration)

        return Response(
            content=wav_bytes,
            media_type="audio/wav",
            headers={
                "Content-Disposition": "inline; filename=tts_output.wav",
                "X-Audio-Duration": f"{duration:.2f}",
                "X-Synthesis-Time": f"{elapsed:.2f}",
                "X-RTF": f"{elapsed/duration:.2f}",
            },
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Synthesis failed: {str(e)}")


@app.post("/tts/stream")
async def synthesize_stream(req: TTSRequest, request: Request):
    """Streaming TTS: returns raw PCM chunks as generated."""
    if not config.enable_streaming:
        raise HTTPException(status_code=403, detail="Streaming is disabled")

    eng = registry.get_default()
    if not eng.model_loaded:
        eng.load()

    voice = req.voice or eng.get_default_voice(req.lang)
    if not voice:
        raise HTTPException(status_code=400, detail=f"No voice for language '{req.lang}'")

    chunk_count = 0
    total_samples = 0
    t0 = time.perf_counter()

    async def pcm_generator():
        nonlocal chunk_count, total_samples
        first_chunk = True
        ttfb = 0.0
        try:
            for result in eng.synthesize(req.text, req.lang, voice, req.speed):
                if first_chunk:
                    ttfb = (time.perf_counter() - t0) * 1000
                    first_chunk = False
                pcm = (result.audio * 32767).astype(np.int16).tobytes()
                yield pcm
                chunk_count += 1
                total_samples += len(result.audio)
            _log.info("POST /tts/stream lang=%s voice=%s text_len=%d chunks=%d audio_len=%.1fs ttfb=%.0fms",
                      req.lang, voice, len(req.text),
                      chunk_count, total_samples / SAMPLE_RATE if total_samples > 0 else 0, ttfb)
        except Exception as e:
            _log.error("Stream failed: %s", e)
            raise

    return StreamingResponse(
        pcm_generator(),
        media_type="audio/wav",
        headers={"X-Audio-Sample-Rate": str(SAMPLE_RATE), "X-Audio-Channels": "1", "X-Audio-Bits": "16"},
    )


@app.post("/tts/sse")
async def synthesize_sse(req: TTSRequest, request: Request):
    """SSE streaming TTS: base64-encoded WAV chunks with metadata."""
    eng = registry.get_default()
    if not eng.model_loaded:
        eng.load()

    voice = req.voice or eng.get_default_voice(req.lang)
    if not voice:
        raise HTTPException(status_code=400, detail=f"No voice for language '{req.lang}'")

    chunk_count = 0
    total_duration = 0.0
    t0 = time.perf_counter()

    async def sse_generator():
        nonlocal chunk_count, total_duration
        first_chunk = True
        ttfb = 0.0
        try:
            for result in eng.synthesize(req.text, req.lang, voice, req.speed):
                if first_chunk:
                    ttfb = (time.perf_counter() - t0) * 1000
                    first_chunk = False
                wav_bytes = eng.audio_to_wav_bytes(result.audio)
                b64_data = base64.b64encode(wav_bytes).decode("ascii")
                chunk_dur = len(result.audio) / SAMPLE_RATE
                chunk_count += 1
                total_duration += chunk_dur
                event = (
                    f'{{"graphemes":"{result.graphemes[:50]}",'
                    f'"phonemes":"{result.phonemes[:50]}",'
                    f'"duration":{chunk_dur:.3f},'
                    f'"audio_b64":"{b64_data}"}}'
                )
                yield f"data: {event}\n\n"
            yield "data: [DONE]\n\n"
            _log.info("POST /tts/sse lang=%s voice=%s text_len=%d chunks=%d audio_len=%.1fs ttfb=%.0fms",
                      req.lang, voice, len(req.text),
                      chunk_count, total_duration, ttfb)
        except Exception as e:
            _log.error("SSE stream failed: %s", e)
            yield f'data: {{"error":"{str(e)}"}}\n\n'

    return StreamingResponse(
        sse_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
    )
