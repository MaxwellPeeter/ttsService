"""Service orchestration layer.

Manages engine lifecycle, configuration, and provides a unified
interface for the API layer.

Engine selection priority:
  1. Environment variable TTS_ENGINE
  2. CLI --engine parameter (sets TTS_ENGINE)
  3. config.yaml engines.default
"""

import os

from .settings import config
from .engines.registry import registry
from .engines.kokoro import KokoroEngine
from .utils.logging import get_logger

_log = get_logger("service")


def _create_cache():
    """Create cache backend from config."""
    cache_cfg = config.cache_config
    backend = cache_cfg.get("backend", "none")
    if backend == "none":
        return None
    if backend == "redis":
        from .cache.redis_cache import RedisCache
        redis_cfg = cache_cfg.get("redis", {})
        ttl = cache_cfg.get("ttl", 86400)
        try:
            return RedisCache(
                host=redis_cfg.get("host", "127.0.0.1"),
                port=redis_cfg.get("port", 6379),
                db=redis_cfg.get("db", 0),
                ttl=ttl,
            )
        except Exception as e:
            _log.warning("Redis unavailable, cache disabled: %s", e)
    return None


def init_service() -> None:
    """Initialize the TTS service: register engines from config."""
    # Resolve language preferences: env var > config
    env_langs = os.environ.get("TTS_LANGUAGES", "").strip()
    languages = None
    if env_langs:
        languages = [lc.strip().lower() for lc in env_langs.split(",") if lc.strip()]
    elif config.languages:
        languages = config.languages

    # Create cache backend if configured
    cache = _create_cache()

    # Register Kokoro engine
    kokoro = KokoroEngine(languages=languages, cache=cache)
    registry.register("kokoro", kokoro)

    # Future: register more engines from config.engines section
    # for name, cfg in config.engines_config.items():
    #     if name == "default" or name == "kokoro":
    #         continue
    #     engine = create_engine(cfg)
    #     registry.register(name, engine)

    _log.info("Registered engines: %s", list(registry.list_engines().keys()))


def resolve_engine_name() -> str:
    """Resolve which engine to load.

    Priority: TTS_ENGINE env var > config.yaml engines.default
    """
    env_engine = os.environ.get("TTS_ENGINE", "").strip()
    if env_engine:
        if env_engine not in registry:
            available = list(registry.list_engines().keys())
            raise RuntimeError(
                f"Engine '{env_engine}' not registered. Available: {available}. "
                f"Check TTS_ENGINE environment variable."
            )
        return env_engine
    return registry.default_name


def startup(engine_name: str | None = None) -> None:
    """Initialize and load the specified engine (or default).

    Args:
        engine_name: Engine to load. If None, resolves from TTS_ENGINE/env var or config.
    """
    init_service()

    name = engine_name or resolve_engine_name()
    _log.info("Active engine: %s", name)

    try:
        eng = registry.get(name)
        eng.load()
        _log.info("Engine '%s' loaded on %s", name, eng.device)
    except Exception as e:
        _log.exception("Failed to load engine '%s'", name)
        raise


def shutdown() -> None:
    """Unload all engines on shutdown."""
    for name in list(registry.list_engines().keys()):
        try:
            eng = registry.get(name)
            eng.unload()
            _log.info("Engine '%s' unloaded", name)
        except Exception as e:
            _log.error("Error unloading '%s': %s", name, e)
